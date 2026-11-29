# Scanned blank as stock

Quarry blocks, logs and spolia are irregular: the stock is a scan, not a box. lithocam reads the scan, cleans it,
makes it a solid and fits the design inside it with the largest margin, then uses the fitted blank as the stock.

| Piece | Where |
|---|---|
| Readers, streaming, markers, cleaning, solid, fit | `python/src/lithocam/scanblank.py` |
| API: `Session.load_blank`, `fit_blank`, `use_blank` | `studio/stone_api.py` (registered by `studio/api.py`) |
| Studio Blank menu | `studio/blank_ui.py` (registered by `studio/app.py`) |
| Tests | `python/tests/test_scanblank.py` |

Ported in part from Frahan StonePack (same author), relicensed under Apache-2.0 by the author: the streaming voxel
downsampler (StreamingCloudReader, VoxelGridSink), the scope of the LAS reader (LazCloudReader) and the marker reader
(MarkerFileReader). The LAS and E57 decoders are new; numpy only, no new package.

## Readers

- Everything `lithocam.scanreg` reads (STL, OBJ, PLY, GLB, XYZ, PTS, CSV, TXT).
- LAS 1.0 to 1.4, point formats 0 to 10, uncompressed: X, Y, Z int32 times the header's scale plus offset, read by
  memory map in chunks. LAZ is refused with a message: it needs a LAZ decoder (lazrs, Apache-2.0/MIT; LASzip, LGPL)
  that lithocam does not bundle. Convert with PDAL (`pdal translate in.laz out.las`), CloudCompare or las2las.
- E57 (ASTM E2807): XML section, every `data3D` scan, cartesian or spherical coordinates as Float or ScaledInteger /
  Integer (bitpack codec), invalid points dropped, scan pose applied, metres to mm. Pages are read with their CRC
  words skipped; the CRC is not checked. Other codecs are refused. Read packet by packet. Checked against files written
  here to the standard (scaled integers and doubles across packets and pages) and on 2026-11-14 against the first two
  scans of a terrestrial laser scanner E57 (345 scans, Leica ScanWorld export): row and column indices reach the
  header's index bounds and every valid point lies inside the scan's `cartesianBounds`. The test
  `test_e57_reader_on_a_scanner_file` repeats that check when `LITHOCAM_E57_SAMPLE` names such a file.
- Markers / ground control points: CSV-like `label, wx, wy, wz[, mx, my, mz]` (a numeric first column = no label),
  Metashape DXF POINT entities, Metashape chunk XML `<markers>`. `marker_transform` fits model to world: Kabsch
  (rigid) or Umeyama 1991 (similarity), with residuals.
- `stream_cloud(path, voxel)`: PLY, XYZ-like text, LAS and E57 folded into a voxel grid as they are read (one centroid
  per occupied voxel), so memory grows with the occupied voxels, not the points.

## Cleaning

`clean(P, k, std_ratio, radius, min_neighbours, component_cell, min_share)`: statistical outliers (mean distance to the
k nearest neighbours above mean + std_ratio std; Rusu et al. 2008, doi 10.1016/j.robot.2008.08.005), radius outliers,
and small components (pieces of the voxelised cloud below a share of the largest). The neighbour search is a voxel
hash over the 27 cells around each point; a point with fewer than k neighbours there counts as an outlier.

## Solid

A closed mesh becomes an `SdfStock` directly. A cloud is voxelised at `cell`:

- `closing`: the shell is dilated `close` cells, the outside is flooded from the grid border, the rest is solid, then
  eroded back. Holes in the scan up to about 2 x close cells are bridged.
- `columns`: each vertical column is solid between its lowest and highest shell voxel, or from `floor_z` up (a block
  scanned from above, standing on the ground).

The surface runs through the centres of the boundary voxels; the narrow-band distance is the city-block voxel
distance (sign exact, magnitude to about a cell).

## Fit

`fit(design_vertices, blank, up, planes, plane_clearance)` finds a rigid placement that maximises the fit margin:
the smallest signed clearance of the design to the blank's surface samples (+ inside; sign from the solid), and the
distance to each joint or vein plane minus `plane_clearance` (the design must stay on one side of each plane). Starts:
the 24 axis-aligned rotations of the design's principal frame onto the blank's, or 12 turns about `up` when the up
direction is fixed; the best starts are refined by a pattern search (translation and rotation steps halved until
below an eighth of a cell and a quarter degree) on a distance grid, and the result is measured exactly at every design
vertex. `FitResult.margin` is the margin map (one clearance per vertex). It is a local optimum of a non-smooth
objective; a negative margin means the design did not fit in any placement tried.

In the studio and the API the fit moves the blank onto the design, so programs keep the part frame. `use_blank` sets
the stock box to the fitted blank's box and writes the blank mesh (part frame) as an STL for the `statue_rough` step's
`blank` parameter. The stock simulation and the other steps still see the stock box.

## Checks

`test_scanblank.py`: LAS round trips (1.2 formats 0 and 3, 1.4 format 6) and the LAZ refusal; E57 round trips with
scaled integers and doubles, a pose and invalid points; streamed text and PLY equal the whole file and chunking does
not change the voxel result; marker CSV, DXF and XML and the rigid and similarity fits; cleaning removes scattered
outliers and a far island; a box scan becomes a solid of the right volume with the right clearances (both methods);
a 60 x 40 x 30 design in a 100 x 80 x 60 blank fits with a 15 mm margin from a far start, up kept; a 200 mm design does
not fit; a joint plane keeps the design on one side; mesh and LAS blanks load; the API loads, fits and uses a blank.
The studio Blank menu compiles but was not run here (no PySide6 in the test environment): visual sign-off is open.
