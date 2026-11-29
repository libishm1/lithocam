# Tolerance profile: compute tolerances from one stated machining tolerance

Date: 2026-11-17. Status: implemented as opt-in (`python/src/lithocam/studio/tolerance.py`), tested
(`python/tests/test_tolerance_profile.py`). No program uses a profile unless asked: without one every step keeps
its own values, and the profile `current` is the identity. Suggested values are labelled as suggested; none was
measured on a lithocam cell.

## Why

A plan should not compute finer than the cell can cut. The statue chord tolerance (0.05 mm) costs 2.3 times the
points of the unrefined passes, while published robot-milled stone deviates by tenths of a millimetre. The profile
states what the cell achieves per stage and derives each compute tolerance from it by one rule.

## The rule

T is the dimensional accuracy the cell achieves at a stage (mm). k independent compute contributions of size e each
grow the result's error to sqrt(T^2 + k e^2). Allow growth by a fraction delta:

    e = T sqrt(((1 + delta)^2 - 1) / k)

Defaults: k = 2 (the part mesh and the posted path), delta = 0.10, so e = 0.324 T. The path share is split as the
planner already splits it: passes refined to e/2 (`statue.refine_chords`), the posted path simplified within e/2 at
the ball centre (`studio.program`). So `chord_tol = e` and the step `tolerance = e/2`, rounded down to 0.001 mm.

## Kinds of tolerance

| Kind | Quantities | How the profile treats them |
|---|---|---|
| Quality, derived | chord tolerance (statue_finish5, statue_rest), path simplification (all statue steps) | written into the steps by `apply_to_station` |
| Quality, floor | scallop (cusp target), rest-ladder leftover limit, coverage threshold | reported when finer than T (`report`): a cusp below T is not achievable |
| Quality, reported | part mesh (decimation tolerance) | reported when above the mesh share e |
| Measurement | voxel and Z-map stock cell | claims of at least one cell; finer claims come from exact distances |
| Safety | link guard (cutting part on links), collision pieces, link sampling, clearance voxel field | never derived; a coarser check resolution needs a tighter threshold (`check_resolution`) |
| Integrity | Cartesian read-back of the posted program | fixed: it checks post arithmetic and frames, not machining |

The chord tolerance is also the gouge limit of the posted-chord gate (CHORD_GOUGE) and of the flute check. A profile
that coarsens it allows gouges up to the new limit; the gate still evaluates every posted move exactly.

`check_resolution(tol, h, r)`: spheres of radius r with centres at most h apart (both ends included) see an
obstacle point at distance D from the axis at a penetration of at least r - sqrt(D^2 + h^2/4). A sphere check that must refuse every pose
the exact check refuses at penetration tol uses the threshold r - sqrt((r - tol)^2 + h^2/4). The test checks this
against random obstacles.

The same spherical cap sets how far apart surface samples may lie. A ball of radius r can pass between the points
of a triangulated sample of a surface, no edge longer than d, and enter by at most r - sqrt(r^2 - d^2/3) without
reaching a point. For an undetected gouge of at most e the points are at most d = sqrt(6 r e - 3 e^2) apart, about
sqrt(6 r e) (Drysdale, Jerard, Schaudt and Hauck 1989, Algorithmica 4, 33-60, 10.1007/BF01553878, Theorem 1 and
equation 1; first given in Drysdale and Jerard 1987, 10.1145/41958.41971; also Jerard et al. 1989,
10.1109/38.20331, equations 1 to 3). At e = 0.3 mm: 3.76 mm for a ball radius of 8 mm, 2.27 mm for 3 mm. The
bound needs r > d / sqrt(3). A flat-end cutter has only the linear bound e = d/2, and the heights of sample points
give no bound on the stone it leaves; a bull-nose cutter takes the ball bound with its corner radius, and its
bound lies between that and r - sqrt(r^2 - d^2/4) (Drysdale et al. 1989, section 7.2). Where the sampled surface
is itself an approximation with error e_s, the two errors add on the side where the true surface lies outside
the approximation and only the larger counts on the other side (Drysdale et al. 1989, equations 4 and 5). That
applies to a planning mesh that lies inside the scan. Stone left between sample points has a weaker bound: it
needs a point inside every triangle and a spacing at least sqrt(3) times smaller, about three times the points
(sections 3.3 and 4.2). No lithocam check applies these rules yet: the leftover and coverage figures are read at
face centroids.

## Suggested machining tolerances (sources)

| Stage | T (mm) | Source |
|---|---|---|
| rough | 2.0 | robot-milled sandstone relief left 2 mm for the carver (Hayes 2015, 10.5194/isprsannals-ii-5-w3-97-2015); robot wire-sawn marble within +/-2 mm (Zhang 2024, 10.1093/jcde/qwae094) |
| semi | 1.0 | robot finishing of limestone within +/-1 mm before manual refinement (Cong 2025, 10.3390/machines13121097) |
| finish | 0.3 | lower end of measured robot-milled stone: RMSE mean 0.29 mm (Cong 2025); RMS 0.68 mm (Niquet-Herrero 2026, 10.1186/s43238-026-00323-2) |
| detail | 0.15 | heavy robot with calibration and online compensation, non-stone, about 0.14 mm (Nan 2025, Chin. J. Aeronaut. 39(9) 103827); floor: path repeatability 0.10 mm of the IRB 6700-200/2.60 (ABB datasheet ROB0252EN Rev.J, 2019) |

Derived at delta 0.10: rough chord 0.648 / simplify 0.324; semi 0.324 / 0.162; finish 0.097 / 0.048; detail
0.048 / 0.024 mm. A stage without a stated or suggested T leaves its values unset and `report` says so.

Stage of a step: its parameter `stage`, else statue_rough rough, statue_finish5 finish, statue_rest and statue_trace
detail. Other steps are not touched.

## Use

```python
from lithocam.studio import tolerance as TP
prof = TP.ToleranceProfile(name="my cell", machining_mm={"finish": 0.4, "detail": 0.2})
station_json, changes = TP.apply_to_station(station_json, prof)
rows = TP.report(station_json, prof, decimate_mm=0.6, robot_rt_mm=0.10)
```

The statue example takes `--tolerance-profile suggested`, `uniform:T` or a profile JSON file; without the option
the stations are written as before.

## Planning mesh simplification, measured

`statue.decimate(V, F, tolerance)` uses manifold3d `Manifold.simplify(tolerance)`. It does not measure the result.
`meshsimplify.measure(V0, F0, V1, F1)` does, with exact point-to-triangle distances both ways:

- forward and backward max and area-weighted RMS;
- the deepest point of the simplified surface inside the input (`inside_mm`, the side where a path planned on it
  cuts into the part);
- the covering radius of the samples (`cover_mm`). The true one-sided maximum is at most the sampled maximum plus
  `cover_mm`, and the sampled maximum is a lower bound.

Measured on the example statue (1000 mm, 150,000 triangles) and on a generated 1.31M-triangle scan-like boulder,
2026-11-21. Sampled max at about 4M points per direction. Times on a 16-thread CPU, nothing else running.

| Mesh | Stated tolerance mm | Triangles | Measured two-sided max mm | Inside mm | Seconds |
|---|---|---|---|---|---|
| statue | 0.6 | 103,680 | 1.150 | 1.150 | 0.15 |
| statue | 0.3 | 134,626 | 0.806 | 0.806 | 0.14 |
| statue | 0.1 | 148,160 | 0.787 | 0.550 | 0.14 |
| boulder | 0.6 | 157,082 | 1.351 | 1.250 | 1.8 |
| boulder | 0.3 | 341,834 | 0.544 | 0.536 | 1.7 |
| boulder | 0.1 | 896,922 | 0.182 | 0.180 | 1.8 |

So the stated decimation tolerance is not a bound on the surface: the measured deviation is 1.8 to 7.9 times it.
Read the `decimate_mm` of a station as about half the planning mesh error, or measure it.

`meshsimplify.simplify(V, F, max_dev_mm=..., rel=...)` simplifies to a stated deviation under a measured contract:

- the measured two-sided max is at most the target plus 1e-9 times the box diagonal;
- a closed input stays a closed manifold;
- otherwise it retries, and after `max_tries` it returns the input.

Options:

- `rel` gives the target as a fraction of the box diagonal (scale invariant).
- `crease_deg` locks the vertices of edges sharper than that angle.
- `keep_border` locks open borders.
- `backend="manifold3d"` runs the present method under the same contract.

The default backend is meshoptimizer v1.3 (MIT, https://github.com/zeux/meshoptimizer). It runs through the optional
module `_lithocam_meshopt`: build `bindings/` with `-DLITHOCAM_MESHOPT_DIR=<meshoptimizer v1.3 source>`, then point
`LITHOCAM_MESHOPT_CORE` at the build folder.

`LITHOCAM_SIMPLIFY=meshopt` switches `statue.decimate` to it. Unset (the default), the output is byte-identical to
before. Set without the module, the present method runs unchanged, with a warning.

What the library error is. meshoptimizer's reported error is an area-weighted mean of squared distances to the
planes of the replaced faces, evaluated in float32 on positions rescaled to the unit box. It is not a bound:

- statue at 0.6 mm: the library alone reports 0.599 mm, and its result measures 3.6 mm and is not closed;
- on a 100 mm sphere, it reports exactly 0.0 for collapses that deviate 0.076 mm.

Its edge collapse also pinches thin parts (edges on 4 or 6 faces, back-to-back face pairs). The retry handles this:

- it drops back-to-back face pairs;
- it locks the input vertices two rings around a pinch;
- it lowers the library target by the measured overshoot while that helps;
- when that stalls, it locks the vertices around each violation.

Results under the contract (meshoptimizer / manifold3d under the same contract):

| Mesh | Target mm | Triangles | Measured max mm | Seconds |
|---|---|---|---|---|
| statue | 0.6 | 145,542 / none passed in 8 tries | 0.584 / - | 13.6 / 36.2 |
| statue | 0.3 | 148,178 / 149,956 | 0.279 / 0.015 | 17.7 / 18.4 |
| statue | 0.1 | 149,684 / 149,968 | 0.085 / 0.015 | 26.6 / 9.3 |
| boulder | 0.6 | 290,876 / 403,968 | 0.524 / 0.528 | 76 / 41 |
| boulder | 0.3 | none passed in 8 tries / 644,580 | - / 0.296 | 191 / 44 |
| boulder | 0.1 | none passed in 8 tries / 1,160,688 | - / 0.090 | 213 / 57 |

The measurement dominates the time: one pass takes 3.9 s on the statue and 23.7 s on the boulder. The bare library
call is 1.9 times faster than `Manifold.simplify` on the statue at 0.6 mm, but its output alone is neither within the
target nor always closed.

Limits:

- The covering radius of the default sampling is 0.7 to 1.3 mm on these meshes. The certified bound is the sampled
  max plus that radius, which is above the target. The sampled max is what the contract checks.
- The sign of `inside_mm` needs a closed, consistently oriented mesh.
- The statue's coarse input (median edge 5.3 mm) leaves little to remove within a true 0.6 mm.

## Display resolution is separate

The profile sets compute tolerances only. Display resolution follows the screen: one pixel on the part at the
current zoom (a 1 m statue on a 1,080 px viewport is about 0.93 mm per pixel; the head at 300 mm in view about
0.28 mm). A coarse plan can be drawn at the screen's resolution and a fine plan need not be drawn at full density.

## Limits

- The suggested values come from published tests on other cells, mostly small parts; the detail value rests on
  metal and plastic tests with compensation. State the cell's own values when known.
- Path accuracy (ISO 9283 AT) of the shipped robots was not found; datasheets give repeatability only.
- The profile does not change safety checks. The link guard's sphere chain (2 mm) under-reads small radii; its
  conservative threshold is computed by `check_resolution` but not applied by default.
