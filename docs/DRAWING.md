# Pen drawing and conformal dot patterns

lithocam draws with a pen on flat and curved stone: SVG and DXF line work, images as stipple dots or hatching,
single-stroke text, and dot patterns that keep an even spacing on a 3D surface. The drawing is laid out in the
plane of a least squares conformal map (LSCM) of the surface and mapped back by barycentric lookup, so angles are
kept and sizes follow the map's local scale.

| Piece | Where | Status |
|---|---|---|
| LSCM, sparse matrix, CG solver, distortion | `include/lithocam/lscm.hpp`, `src/lscm.cpp`, `tests/test_lscm.cpp` | done; Python binding entries in `bindings/manifest.json`, waiting for the next bindings rebuild |
| LSCM in numpy (used until the module has `lscm`) and the map lookup | `python/src/lithocam/conformal.py` | done |
| SVG and DXF readers | `lithocam/drawing/svg.py`, `dxf.py` | done (subset, below) |
| Stipple (weighted Voronoi), hatching | `lithocam/drawing/stipple.py`, `hatch.py` | done |
| Single-stroke text (Hershey) | `lithocam/drawing/text.py`, `drawing/data/` | done |
| Drawing on a surface, dots even in 3D, pen moves | `lithocam/drawing/surface.py` | done |
| Studio steps | `studio/draw_ops.py` (generators), `studio/draw_steps.py` (catalogue) | done |
| Example | `examples/draw_on_relief.py` | done |

## The conformal map

LSCM (Levy, Petitjean, Ray and Maillot 2002, doi 10.1145/566654.566590). Each triangle is laid out in its own
orthonormal frame; the Cauchy-Riemann residual of the linear map on the triangle, weighted by its area, is summed
over the mesh. Two pinned vertices far apart (a double sweep on the boundary) fix translation, rotation and scale;
the rest of the boundary is free. The least-squares problem is solved by Jacobi-preconditioned conjugate gradients
on the normal equations, in compressed sparse rows, all written in lithocam. The start is the projection on the
best-fit plane moved onto the pins, so a near-flat relief converges in a few hundred iterations.

After the solve, uv is scaled so the total uv area equals the 3D area, then turned and moved by the similarity
that best fits the plan (x, y) of the vertices. On a surface seen from +z, uv then reads like plan millimetres.

Per triangle the Jacobian of the map has singular values s1 >= s2: the angle distortion is s1 / s2 (1 =
conformal) and the area ratio s1 s2. A conformal map is locally a similarity, with the local scale
s = sqrt(3D area / uv area) (`ConformalMap.scale`, 3D length per uv length).

Property tests (C++ and numpy, mm, m and quarry scales): a planar mesh anywhere in 3D maps to a similarity of its
plane (angle and area 1 within 1e-6); a developable cylinder strip unrolls (1 within 1e-5); a random rigid motion
of a curved patch gives the same map up to a similarity; the CG solver equals a dense normal-equation solve; bad
meshes are refused. The C++ and the numpy versions agree to 5e-6 mm on the 600 mm padma relief (16 641 vertices),
checked with a scratch binding; the repository test compares them once the module has `lscm`.

LSCM does not promise an injective map on strongly folded surfaces. The tests check orientation on relief-like
patches (slopes up to about 45 deg); `ConformalMap.summary()` reports the flipped faces of any map.

Lookup (ported from Frahan StonePack's barycentric mapper, same author): a uv point is located in its face on a
uniform grid; its 3D point and normal are the barycentric blend of that face's corners (normals from the area
weighted vertex normals). A point slightly outside the chart (within a tolerance) takes the nearest face; a point
further out is reported as off the chart, never moved.

## Drawing sources

| Source | Reads | Not read (reported in `Drawing.notes`) |
|---|---|---|
| SVG | path (M L H V C S Q T A Z, absolute and relative), line, polyline, polygon, rect (rx, ry), circle, ellipse; nested transforms (matrix, translate, scale, rotate about a point, skewX, skewY); mm per user unit from width / height and viewBox | text, use, image, clip paths, masks, fills, stroke widths |
| DXF (ASCII) | LINE, LWPOLYLINE and POLYLINE with bulges, ARC, CIRCLE, ELLIPSE, SPLINE (de Boor, rational; fit points as a polyline when there are no control points) | INSERT, TEXT, MTEXT, HATCH, DIMENSION, binary DXF; $INSUNITS is reported, not converted |
| Image, stipple | weighted Voronoi stippling (Secord 2002, doi 10.1145/508530.508537): Lloyd iterations on the image raster, darkness as the density | |
| Image, hatch | one family of parallel lines per darkness level (45, 135, 0, 90 deg), boustrophedon | |
| Text | Hershey Simplex fonts `futural` and `rowmans` (`drawing/data`, licence and acknowledgements in `HERSHEY_NOTICE.txt`), cap height in mm, left / centre / right, newlines | characters outside ASCII 32 to 127 are refused |

A height-field `.npz` is accepted as an image: its slope magnitude is the darkness, so a relief's carved edges
come out dense (used by the example).

## On the surface

Placing. The drawing is centred on a plan point (x, y), taken to uv through the face under it. With "size in 3D at
the centre" on, the drawing is scaled by 1 / s at its centre, so it has the asked size in 3D there; away from the
centre it grows or shrinks with s. The step report gives s at the centre and its range under the drawing.

Strokes are sampled in uv at step / s_max, so 3D samples are at most `step` apart, and split where they leave the
chart.

Dots even in 3D. Lloyd relaxation in uv with the density multiplied by s^2 (the 3D area per uv area) spreads the
dots evenly over the 3D area. The count is the 3D area over the hexagonal cell spacing^2 x sqrt(3) / 2 unless
given. The relaxed spread is close to but not exactly hexagonal: its mean nearest-neighbour distance comes out
near 0.9 x the spacing (10.7 mm for 12 mm on the test bump). On a Gaussian bump whose map scale varies by more than
20 %, the corrected spread has a lower nearest-neighbour coefficient of variation than the uncorrected one, and the
spacing on the bump top matches the flat within 12 % (`tests/test_drawing.py`).

## The pen

There is no pen kind in lithocam's tool library: a pen is a drag tool (kind `knife`, profile `pen`; kerf = line
width, stickout = tip out of the holder; `draw_ops.pen_tool`). The stock simulation has no removal model for it,
so a pen removes nothing. The end-effector presets `ur10e_pen_example` and `kr120_pen_example`
(`studio/spindles.py`) are a spring-loaded holder of example size.

Moves (the studio move format, kind, tip point, tool axis): the pen axis is the surface normal. A stroke is a rapid
to the lifted start (`lift` mm along the normal), a plunge (pen down) to `press` mm below the surface, feeds along
the pressed samples, and a rapid to the lifted end. A dot is a plunge and a retract. `press` drives the
spring-loaded pen into the surface so the spring holds the tip on it through small surface and robot errors; there
is no force control (the hardware gate is dormant). Links go straight between lifted points when that clears the
surface by `lift` (a height grid of the mesh, for surfaces seen from +z); otherwise they rise, cross and come down.
"clearance" links go to the clearance plane.

The program posts no spindle and no water records for a pen step, only a comment; feeds are required on the step
(there is no sourced drawing feed). The pen is round, so the planner picks the spin about the axis.

## Studio steps

| Step | What it does |
|---|---|
| `draw_svg` | SVG or DXF line work, `width` mm on the surface at (x, y), rotation |
| `draw_image` | stipple (dots, Lloyd iterations, gamma) or hatch (spacing, levels) of an image or a height-field `.npz` |
| `draw_text` | single-stroke Hershey text, cap height, font, alignment, letter spacing |
| `dots_conformal` | dots `spacing` mm apart in 3D over the region, optional density image; "correct the map's area change" off only to compare |

Common: region (plan box of the faces mapped), faces up within (deg of +z), press depth, pen-up height, sample
spacing, links, feed. `draw_ops.REPORTS` holds per step the strokes, dots, drawn and link lengths, samples off the
chart, the map summary (backend, CG iterations, residual, angle distortion mean and max, scale range, flipped faces)
and for `dots_conformal` the requested and placed dots and the 3D nearest-neighbour mean and coefficient of
variation.

## Example

`python examples/draw_on_relief.py` draws on the 600 mm padma relief (planned at stride 4, 128 x 128 grid): 1500
stipple dots of the relief's own slope image, 360 mm wide; "PADMA" in 30 mm Hershey capitals; dots 15 mm apart in
3D over the whole panel. It expands the program for the UR10e and the KR120, posts URScript and KRL with the joint
read-back, prints the numbers and renders the plan and robot frames.

Run of 2026-11-14 (numpy LSCM, the module not yet rebuilt):

| Quantity | Value |
|---|---|
| Map of the panel | 14 638 vertices, 28 560 faces, 3243 CG iterations, residual 1e-8; angle distortion mean 1.0019, max 1.160; scale 0.88 to 1.31; no flipped face |
| Stipple | 1500 dots requested, 1500 placed, none off the chart |
| Text | 14 strokes, 451 mm drawn; scale under the text 1.03 to 1.14 |
| Even dots, 15 mm | 1636 requested, 1636 placed; 3D nearest neighbour away from the border: mean 13.3 mm, CV 0.087 (0.097 without the area correction); on the most stretched faces (scale > 1.08) mean 12.5 mm corrected, 14.1 mm uncorrected |
| UR10e | 26 914 samples, 0 unreachable, largest joint step 4.84 deg, URScript posted, read-back equal |
| KR120 | 26 466 samples, 0 unreachable, largest joint step 5.03 deg, KRL posted, read-back equal |

## Limits

- Force-controlled drawing is out of scope until the hardware gate; press depth stands in for it.
- LSCM leaves area distortion free; a strongly curved region needs a smaller region (several charts).
- Links are checked against a height grid of the mapped surface, which suits surfaces seen from +z; on undercut
  surfaces use clearance links.
- The SVG and DXF readers are subsets (table above).
