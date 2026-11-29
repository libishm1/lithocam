# Wire roughing of a free form (`lithocam.wirerough`, stage W2a)

Status: geometric prototype, simulation only. It plans planar wire curves from a mesh and checks their safety rules.
It plans no robot motion, it is not a studio step yet and nothing is posted. Not yet checked by eye by the owner.

## What it is

A straight diamond wire cuts ruled surfaces. The simplest long one is a general cylinder: a planar curve swept along
the wire direction. Seen along that direction, a scanned statue has an outer contour (its silhouette). A smooth curve
just outside that contour, extruded along the view, is a cut the wire can make and that removes a large piece of
stone without touching the part. Repeating this from several views roughs the block down towards the statue.

This is the method of Zhang et al. 2025, arXiv 2509.00840 (outer contour, smooth enclosing B-spline curve with a
hard collision-free constraint, greedy choice of the next view by the material removed). The code here is written
from the method; no code and no number of the paper is used. Two changes for stone and for robot cells:

- the views are the cell's own: turntable angles, with an optional tilt of the wire towards the table axis, all
  given by the caller; no free view sphere;
- each cut is checked against the part by an exact distance and refused when it comes closer than the allowance
  (a lower bound that is never crossed, as in the per-cut objective of the RoboCut method, ACM TOG 39(4) 98,
  2020, but as a hard refusal instead of a penalty).

Where it sits: it replaces the hand-made "side and front profiles" of the statue example
(`examples/statue_turntable.py`, `wire_blank`) with an automatic, longer sequence. Its curves go to stage W2b, which
builds each cut as an exact ruled B-rep face and the envelope solid; the thesis wire pipeline (stage W1) then plans
the cuts on that envelope.

## Method in plain words

1. Contour (`contour.py`). Every triangle is projected along the view onto the view plane and rasterised
   conservatively at the caller's resolution: a pixel is set when its square touches a projected triangle.
   Overlapping, flipped, open or non-manifold triangles need no repair, because only the union of the projections
   counts. Holes are filled for the outer contour and reported separately. The outer polygon runs along pixel
   edges, so it contains every projected vertex. The distance of a point to the projected part is computed exactly
   from the projected mesh edges that can lie on the outline (an edge whose two triangles project to opposite sides
   of it is covered and is skipped).
2. Curve (`curve.py`). The curve is the path of the wire axis; its kerf edge, the stone surface left by the cut, is
   kerf / 2 inside it. On the raster, the filled part is grown by allowance + kerf / 2, then closed with a disc of
   radius 1.25 x min_radius (concave pockets narrower than that are bridged and reported), then made a union of
   discs of the same radius (convex tips sharper than that bulge outward instead of being cut). Fixtures such as
   the turntable, grown by the caller's fixture clearance + kerf / 2, join the region: a curve that comes that
   close to one ends there (an open curve). There is no run-on into a fixture. A cubic B-spline is fitted by
   least squares to the boundary, then corrected in a loop with the exact distance: where it follows the grown
   outline it is moved onto the clearance, wherever it is closer than the clearance it is pushed out, wherever its
   radius of curvature is below min_radius its fairing weight is raised.
3. Views and stock (`views.py`). The stock is a signed distance grid (`lithocam.sdfstock.SdfStock`) of the stock
   box. A cut keeps the prism of its kerf-edge region along the view; the grid takes the maximum of the two signed
   distances. Each remaining view is scored by the stone its cut would remove from the stock left; the best is cut;
   the loop stops at the caller's cut count, below the caller's least gain, or at the caller's target stone-left
   volume. Ties go to the lower view index, so the plan is deterministic.
4. Plan (`plan.py`). The cuts in order with their view, table angle, tilt, curve, removed volume, stone left and
   least distance; the stone-left thickness over the part after every cut; the regions the wire cannot reach.

The second seeding mode (section curves scored by the uncut surface they face, as in RoboCut) is not built.

## Inputs the user must give

No value below has a default; none comes from a paper. The example script labels its values as examples.

| Input | Meaning |
|---|---|
| mesh (V, F) and stock box | the part and the block, same frame, mm |
| `allowance` | least stone left over the part after the wire, mm; the milling takes the rest |
| `kerf` | width the wire removes, mm (the bead size of the wire tool) |
| `min_radius` | least radius the wire path may bend to, mm |
| `resolution` | pixel of the view raster, mm; at most half of allowance + kerf / 2; the curve check samples every half pixel |
| `cell` | stock grid cell, mm |
| `turntable_axis`, `zero_direction` | table axis and the wire direction at table angle 0, in the part frame |
| `table_angles_deg`, `tilts_deg` | the table positions and wire tilts the cell can hold |
| `max_cuts`, `min_gain_mm3`, `target_left_mm3` | stop rules |
| `patch_threshold_mm` | report part regions with more stone left than this |
| `fixtures` | meshes no wire line may cross (the turntable top); optional; rasterised conservatively |
| `fixture_clearance` | least gap between the wire and every fixture, mm; required when fixtures are given |
| `seed_cuts` | the caller's own closed wire-axis curves to cut first, as control points of a closed uniform cubic B-spline; they pass every check a view curve passes; optional |

## What it refuses

- A curve whose certified least distance from the kerf edge to the part is below the allowance. The certificate:
  uniform parameter samples refined until the chords are at most half a pixel; c is the longest chord actually
  produced, d0 the least sampled axis distance, M the largest second-derivative control point (a bound of |C''|
  over the whole cubic) and dt the parameter step; the curve between samples keeps sqrt(d0^2 - c^2 / 4) - M dt^2 / 8.
- A curve whose wire comes closer to a fixture than the fixture clearance (same certificate on the exact fixture
  distance).
- A curve whose least radius of curvature is below `min_radius`. This check is SAMPLED (4 x the clearance samples, the same samples in the fit loop, which accepts at 1.01 x min_radius); it is not a bound between samples.
- A seed cut that fails any of these checks. A seed is the closed cubic B-spline of its control points, so its
  checks do not depend on how densely a shape is sampled. Outlines that are only to be measured go to `evaluate_outlines()`, whose result holds no cuts.
- Non-finite input (vertices, stock box, any number or direction): `WireRoughInputError`, before any work.
- Inputs that cannot hold the clearance: a resolution coarser than half of allowance + kerf / 2, a raster too small
  for the minimum radius, a part outside the stock box.

- A curve whose kept region does not hold the whole filled outline (an open curve that does not close onto the
  fixture).
- A cut that fails the independent 3D stone check run just before it is applied: the stone it would leave over any
  part centroid off the stock faces must be at least the allowance less half a pixel.

Every refusal is listed in `refused` with its reasons; a refused cut is never applied to the stock. Curve pieces
that lie wholly outside the stock seen along the view cut nothing; they are counted in `pieces_outside_stock` and
left out of the cut.

## Accuracy, stated once

- Outer contour: at most one pixel diagonal outside the true outline; it contains every projected vertex.
- Least distance: exact (mesh edges), sampled every half pixel, certified as above.
- Stone-left volume: planar cut faces are exact on the grid; a curved one carries at most half a pixel of the view
  raster on its kerf edge plus the sub-cell error of the occupancy estimate. The tests bound the error by the
  lateral cut area x (resolution / 2 + cell / 8).
- Thickness: at the triangle centroids, the distance to the nearest face of the stock left: the least of the stock
  box depth and the in-plane distances to each cut's kerf edge (exact for a box cut by prisms), within half a pixel.
  The stock bottom counts as a face, so the part's base on the table reads 0, and stone over a pocket near the base
  reads no more than its height above the table.
- Method constants: the target region is built with 1.25 x min_radius so the spline's small position error stays
  inside the caller's bound; the raster field is blurred by one pixel before the target is traced.

## Numerical values in the code (not physical; kept and stated here)

| Value | Role |
|---|---|
| target radius 1.25 x min_radius | fit margin: the spline's position error stays inside the caller's radius |
| fit rounds 40, fairing weight 0.02, end weight 1e4 | least-squares fit and its correction loop |
| local fairing cap 64; sag bound 0.01 pixel (sets the sample density) | correction loop; certificate |
| check step resolution / 2 (caller may set it) | verification sampling; the certificate accounts for it |
| slack 0.02 pixel + step^2 / 8 (1 / clearance + 1 / R) | distance the fit keeps beyond the clearance so the certificate passes |
| smallest pocket reported 4 pixels^2; probe raster pad 4 pixels | reporting |
| through-hole label at half the patch area | reporting threshold; every patch also reports its hole-adjacent area |
| distance culling bound 64 pixels; blur 1 pixel; stock grid pad 2 cells; raster_pad | numerical |

Physical values are all caller arguments with no default: allowance, kerf, minimum radius, fixture clearance,
table angles, tilts, stock box, stop rules, patch threshold. The former run-on of 4 pixels into a fixture is gone.

## Limits

- Concave regions that no view sees (a notch, the inside of a crook, the space between legs over the table) stay
  full of stone. They are reported as patches with their area and thickness.
- Through holes stay full: a straight wire cannot enter one without cutting the part. A patch is labelled a through
  hole when at least half its area lies within max(2 resolution, patch threshold) of a hole of the projection in a
  probe view (the candidate views, the table axis, the part's three principal axes); every patch reports its
  hole-adjacent area. On a statue many silhouettes hold small gaps, so the label is a hint, not a proof.
- The envelope is a roughing shape, not the statue. Milling follows.
- Wire bow, the wire guard, freed pieces, reach and frame volumes are not checked here; they are checked on the
  envelope by the wire pipeline (W1) and the studio's wire step.

## From curves to an exact ruled B-rep (W2b) and to the wire pipeline

Each planned cut carries plain data: the wire direction d, the view frame (u axis, v axis), the plane depth of the
curve (through the stock centre) and the extrusion range along d that spans the stock, and per curve piece a cubic
B-spline (degree, full knot vector, control points in the view plane and in the part frame; closed pieces are
periodic, stored wrapped) plus a polyline. W2b builds each piece as a curve in the B-rep worker (docs/BREP_WORKER.md),
extrudes it along d over the extrusion range (a general cylinder: ruled and developable, both wire ends move
alike), trims the faces against the stock box and against each other with booleans, and writes the envelope solid
as STEP with its face adjacency. The kerf is applied there or by the wire pipeline: the curve is the wire axis, so
the stone surface is the face offset by kerf / 2 towards the part. W1 then groups the faces into sweeps, orders the
cuts with their freed pieces, picks table angles and checks reach, frame volumes and leads, as on a designed part.

## Example

`examples/wire_rough.py --out OUT` runs the statue scan of the statue example with labelled example values and
writes the plan JSON, one picture per cut, the stone left after 2, 4 and 8 cuts and at the end, a chart of stone
left against cut number and a table against the hand-made profiles.

The numbers of the latest run are in the run output (comparison.md and wire_rough_plan.json written by the example), not copied here, so they cannot go stale.
