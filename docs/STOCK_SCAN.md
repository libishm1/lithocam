# Scanned stock: a scanned rock as the stock (stages S1 and S2)

A user scans an irregular rock, loads the scan as the stock, and lithocam says where the part fits inside it, or why
it does not. Package `lithocam.stockscan` (Python, numpy; manifold3d optional for a second closed check; PySide6
optional for the pictures). Geometry and simulation only: nothing here moves a machine. It is not wired into the
planner or the studio yet (stage S3 below).

The package builds on `lithocam.scanblank` and `lithocam.scanreg` (docs/SCANNED_BLANK.md): their file readers,
`Marker` and `marker_transform`, `Blank` and `fit`. It adds the stated unit, the health report, the repair with the
containment rule, the registration bounds, the two solids from the scan uncertainty, the fit with allowance and
rotation limits, the exact check of a placement, and typed refusals. scanblank stays the route for point clouds
(LAS, E57, XYZ) and for joint and vein planes in the fit.

## What a user does, in order

1. **Read the scan with its unit.** `scan = io.read_scan("rock.ply", unit="m")`. STL (binary, ASCII), PLY (ASCII,
   binary little-endian), OBJ. The unit is required: mm, cm, m or inch. A file without faces is refused (NO_FACES):
   mesh the cloud first, or use the cloud route of scanblank. `io.bbox_report(scan, plausible_mm=(a, b))` gives the
   box in mm and in the stated unit, and warns when the largest extent is outside the caller's range `a .. b` (there
   is no built-in range; without one there is no warning).
2. **Look at its health.** `health.health_report(V, F)`: counts, components, open loops (length, plane fit, near
   planar or not: a large near-planar loop is the usual open underside), non-manifold edges and vertices, duplicate
   and degenerate faces, flipped or inconsistent orientation, self-intersections (exact on all candidate pairs, or a
   seeded sample above a budget; the report says which), a noise figure, watertight, volume.
3. **Repair it.** `repair.repair(V, F, containment_tol_mm=..., ...)`: each step optional and reported (counts, volume
   before and after when closed, largest displacement): merge vertices, drop degenerate and duplicate faces, keep
   components (the dropped ones are reported as declared not rock), orient outward, close the underside on the table
   plane (or a plane fitted to the open loop and lowered to the lowest scan point), fill small holes, bounded
   smoothing (or outward-only smoothing). The result is a closed, outward mesh, or a `RepairRefused` with a code.
4. **Place it in the cell.** `register.fit_point_pairs(scan_pts, cell_pts, max_residual_mm, max_scale_error)`: three or
   more points picked on the scan and the same points measured on the rock in the cell frame; with
   `rock_points`, `pick_error_mm` and `max_predicted_error_mm` it also refuses picks bunched on one spot (CLUSTERED)
   and a placement whose predicted error at the farthest rock point is over the bound. Or by hand:
   `register.from_matrix(T)`.
5. **Make the stock.** `stock.ScannedStock(V, F, registration, uncertainty_mm, cell_mm)`: the scan in the cell frame,
   OUTER (grown by the uncertainty: stone may be here; for collision) and INNER (shrunk by it: stone is certainly
   here; for the fit and for cutting). `to_sdfstock("inner" | "outer")` gives a `lithocam.sdfstock.SdfStock`;
   `as_blank("inner")` gives a `scanblank.Blank`.
6. **Fit the part.** `fit.fit_part(part_V, part_F, stock, allowance_mm, rotation="fixed" | "axis" | "free", axis=...,
   up=..., face_down=...)`: the placement (4x4 part to cell), the least margin and where, a margin per part vertex,
   volumes, the search size; or a refusal with the best placement and where the part sticks out.
   `fit.verify_placement(part, stock, T, allowance_mm)` checks any placement exactly (also scanblank.fit's).

`examples/stock_scan.py` runs the whole chain on three scanned stones and writes JSON reports and PNG pictures.

## What the user must measure and enter

Nothing below has a default from any source. Where the API has no value it refuses, or (uncertainty only) uses 0
and flags it.

| Input | Where | Why |
|---|---|---|
| Unit of the scan file | `read_scan(unit=)` | A scan in metres read as mm is a 1000 times wrong stone. |
| Plausible size range (optional) | `bbox_report(plausible_mm=)` | Catches a unit error before anything else. |
| Containment tolerance | `repair(containment_tol_mm=)` | How far outside the repaired solid a scan point may lie. |
| Table plane (or "fit") | `repair(underside=Plane(point, normal))` | Where the open underside is closed. |
| Hole size to fill | `repair(fill_holes_up_to_mm=)` | Larger openings are refused, not guessed. |
| Point pairs, >= 3, spread | `fit_point_pairs(scan_pts, cell_pts)` | Scan picks and cell measurements of the same points, mm. |
| Residual bound | `fit_point_pairs(max_residual_mm=)` | Refuses a placement worse than the user accepts. |
| Scale bound | `fit_point_pairs(max_scale_error=)` | Refuses a unit or scale error. |
| Recess limit behind openings | `ScannedStock(recess_mm=)` | How far unseen rock behind a closed opening may recede; required when repair closed any opening. |
| Scan uncertainty | `ScannedStock(uncertainty_mm=)` | How far the real surface may lie from the scan (scan + registration + anything else). Missing: 0, flagged, and no fit is ok unless the caller accepts it. |
| Grid cell | `ScannedStock(cell_mm=)` | Grid of the two solids; sets the grid error. |
| Allowance | `fit_part(allowance_mm=)` | Stone to leave round the part. |
| Rotation limits | `fit_part(rotation=, axis=, up=, face_down=)` | Bedding or grain kept, a face down, or free. |

## Refusals and what they mean

| Code | Raised by | Meaning |
|---|---|---|
| NO_UNIT, BAD_UNIT | io | The unit was not stated, or is not mm, cm, m, inch. |
| NO_FACES | io | A point cloud: this route needs a mesh. |
| FORMAT, EMPTY | io | The file cannot be read as STL, PLY or OBJ, or has no vertices. |
| TABLE_PLANE_CUTS_SCAN | repair | Scan vertices lie below the given table plane by more than the tolerance: closing there would remove rock. Check the plane or its frame. |
| UNDERSIDE_NOT_SIMPLE | repair | The open loop projected on the plane crosses itself: wrong plane or the loop is not the underside. |
| UNDERSIDE_CROSSES_SCAN | repair | A new wall or cap face crosses the scan. |
| NO_OPEN_LOOP | repair | Underside closing asked for a closed scan. |
| HOLE_FILL_CROSSES_SCAN | repair | A hole fill crosses the scan. |
| SMOOTHING_REMOVES_ROCK | repair | Smoothing moved the surface inside the scan beyond the tolerance; use outward_only or a smaller bound. |
| NOT_ORIENTABLE | repair | Faces cannot be given one winding. |
| NOT_CLOSED | repair | Openings remain (larger than the fill size, or not the underside); the report lists them. |
| SELF_INTERSECTING | repair | The result has crossing faces (often from the scan itself). |
| CONTAINMENT | repair | A repaired solid that does not contain the scan within the tolerance. |
| TOO_FEW, SHAPE | register | Fewer than 3 pairs, or unequal lists. |
| COLLINEAR | register | Second / first singular value of the centred points below `min_spread_ratio` (0.05, a method threshold the caller may change): the turn about their line is not determined. |
| SCALE | register | The pairs imply a scale beyond the bound: a unit or scale error (factors near 1000, 25.4, 10 are named). |
| RESIDUAL | register | A residual above the bound; leave-one-out names the suspect point. |
| NOT_RIGID | register | A hand matrix that scales, shears or mirrors. |
| NOT_CLOSED, INSIDE_OUT | stock | The stock mesh is open or inverted: repair it first. |
| DOES_NOT_FIT | fit | The least margin of the best placement found is negative. The result keeps that placement and lists the regions that stick out, with the worst point and how far it lies outside. |
| MARGIN_NOT_PROVEN | fit | The least lattice margin is positive but its lower bound (minus the lattice covering radius) is not: `ok` is decided on the lower bound. Refine the lattice (`verify_spacing_mm`) or accept less. |
| ENTERS_UNSEEN_REGION | fit | The part fits the repaired solid but enters the region the scanner did not see (closed underside, hole fills, outward smoothing). `allow_unseen=True` accepts it; the result records UNSEEN_ALLOWED. |
| CLUSTERED | register | The picks spread less than `min_rock_spread_ratio` (0.25) of the rock's spread (RMS from the centroids). |
| PREDICTED_ERROR | register | The predicted placement error at the farthest rock point exceeds the caller's bound. |
| COPLANAR | register | The scan picks lie near one plane (third / first singular value below 0.05): a mirrored frame cannot be detected. `allow_coplanar=True` accepts, recorded. |
| UNCERTAINTY_NOT_GIVEN | fit | The stock has no stated uncertainty: never ok unless `accept_unstated_uncertainty=True` (recorded). |
| MIRRORED | register | The pairs fit a reflection far better than a rotation, or a hand matrix has det R < 0. |
| NEGATIVE, NON_FINITE, EMPTY | all | A negative or non-finite allowance, uncertainty, cell, bound, coordinate or matrix, or an empty mesh. |

## What is exact and what is on a grid

Exact (up to floating point): the health counts; the containment check (exact point-to-triangle distance, sign from
the angle-weighted pseudo-normal); the registration fit and its residuals; the scan volume (divergence theorem);
the fit's final verification and margin map (exact signed distance at every point of a lattice on the part
surface). The lattice has a covering radius r (reported): the true least margin lies in
[least margin - r, least margin].

On a grid: OUTER and INNER as solids, their volumes and display meshes, and the fit SEARCH. The grid is the one
`SdfStock.from_mesh` lays out; inside or outside comes from its ray-parity scan; every node within u + 3 cells of a
surface holds its EXACT distance, farther nodes a jump-flooded distance to a real surface point (never below the
truth). Between nodes the value is trilinear; where all eight corners are exact it is within E = cell x sqrt(3) / 2
of the truth (the distance is 1-Lipschitz and the trilinear weights have variance at most cell^2 / 4 per axis).
Readings are moved by E to the SAFE side: OUTER = grid - u - E never reads empty where the repaired solid grown by u
has stone; INNER = grid_certain + u + E never reads stone where the certain solid shrunk by u has none. Where a corner
is not exact the point lies more than u + cell from the surface and neither reading can change sign wrongly. The
tests check both on a sphere and a box (zero violations in 20000 random points). The error measured on a node
sample is reported as a sample, not as a bound. A fine cell keeps E small.

The unseen region. Repair adds stone the scanner did not see. The CERTAIN solid is the scan faces at their positions
before smoothing, each opening closed flat by a fan to its loop centroid, minus every point within `recess_mm` of
any of those closures, the main opening and the holes alike. `recess_mm` is the caller's limit of how far the unseen
rock behind an opening may recede: there is no default; 0 states that the rock is solid right behind every opening
and every result then carries ASSUMED_SOLID_BEHIND_OPENING. The earlier rule that took each hole's own radius as
its recess limit is gone: `recess_mm` alone bounds the unseen recess, for every opening. OUTER uses the repaired solid (stone may be
there); INNER and the fit use the certain solid (it may be empty). Build the stock with
`ScannedStock.from_repair(repair_result, ...)`; the plain constructor needs `unseen=RepairResult.unseen()` or the
statement `unseen=ALL_SEEN` for a closed scan repair did not add to.

The fit search is a deterministic grid of rotations (fixed, `n_axis` turns about an axis, or `n_dirs` directions x
`n_spins` turns), a pattern search of the translation per rotation, a joint refinement of the best `top_k`, and an
exact check of the best `verify_k`. It reports its size and time. It is not a proof of the global best placement.
The roughing volume outside the part within the rock is rock minus part for every placement inside the rock, so it
cannot rank fitting placements; it is reported as the volume to remove.

Not detected: coplanar overlapping faces in the self-intersection test; touching (not crossing) faces.

## How this becomes the station stock (stage S3)

After planner round 9 merges: the station stock may be a `ScannedStock` instead of the box. The stock guard and the
collision checks take OUTER; the Z-map and SDF simulations start from `to_sdfstock("inner")` for "is there stone to
cut" and use OUTER for "may there be stone in the way"; the freed-piece model and the pictures take the scan; the
result file records which stock was used, the registration statement and residuals, and the uncertainty. The box
stays the simple case. The studio's Blank menu (scanblank) today makes the fitted blank's BOX the station stock and
passes the blank STL to statue roughing only; S3 and S6 replace that with the registered scan.

## What it does not know

A scan sees the outside of the rock only. Nothing here knows fractures, voids, veins, bedding or weathered rind
inside the rock: that is the quarry and ground-penetrating radar side, outside this stage (scanblank.fit takes
joint and vein planes the user enters). The flat fills of holes and the closed underside follow the scan's opening,
not the rock: where the unseen rock bulges out of an opening the solid is smaller than the rock there, so the
uncertainty should cover the largest such bulge the user expects (the hole sizes are reported). The closed
underside is the opposite case: the vertical wall from the open loop down to the table and the flat cap hold rock
only where the real rock fills them, which the scan did not see. The repair reports this volume
(`underside.unseen_volume_added_mm3`); INNER and the fit exclude it (see "The unseen region"). No hardware check of
the registration exists. The part must be a closed, outward mesh; its tessellation error adds to the margin.
