# Scan registration and surface comparison

lithocam compares three surfaces of one part in the work frame (mm):

- the **design** (the station's part: STL or height-field relief),
- the **milled** result as simulated (a Z-map run of a top-down program, `.npz` from `studio.process.zmap_stock`, or the final voxel SDF stock of a stock run),
- a **scan** of the real part (mesh or point cloud).

The scan is first registered on the design. Each comparison then reports distances both ways.

The C++ core does the work: `include/lithocam/registration.hpp`, `src/registration.cpp` and `tests/test_registration.cpp`. Python reaches it through `_lithocam`, with `lithocam.scanreg` on top. Without a core that has these kernels, `lithocam.scanreg` falls back to the numpy reference `lithocam.surfcompare`, which then also serves as the oracle in `python/tests/test_scanreg.py`.

## Credit: ported from Frahan StonePack

The registration is ported from Frahan StonePack's `PointCloudIcp` (`src/Frahan.StonePack.Core/ScanIngest/PointCloudIcp.cs`, same author). The author relicensed it under Apache-2.0 for lithocam. Frahan stays GPL-3.0, and its licence file is unchanged. Every ported file carries the line "Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author."

**Kept from Frahan, with the reasons recorded there:**
- **A hashed-grid nearest neighbour.** Frahan dropped a native Geogram kd-tree because it access-violated and killed the host process on healthy inputs.
- **Robust pre-alignment.** The clouds are pre-aligned only when they are far apart. The centre is the per-axis median, and the extent is the 5..95 % spread, so a single stray return cannot move the start (Frahan KB-14).
- **A unit check.** When the two extents differ by more than 5x, a warning says so: rigid ICP cannot fix a scale difference.
- **Scale-relative settings.** The convergence tolerance is relative to the extent (extent x 1e-6), never absolute.
- **A point budget per scale** (60k).
- **A coarse-to-fine ladder** (source voxels of extent / 60, extent / 200, then full resolution).
- **Trimming.** Each iteration drops the worst fraction of pairs by distance (10 %).

**Changed in the port:**
- **The step is point to plane by default.** It is the 6x6 small-angle system, solved by a pseudo-inverse about the pair centroid. Frahan's `UsePointToPlane` option exists but its iteration always runs the point-to-point Horn step. The point-to-point Horn step is kept here as an option.
- **The grid search is exact for every query.** The 27-cell search is exact when the best distance is within the cell. Otherwise a best-first descent over coarser grids takes over. The coarser grids are cells 2h, 4h and so on, in Morton order, so each coarse cell is a contiguous point range. This replaces Frahan's ring expansion with a brute-force fallback.
- **The RMS-plateau stop is 1000x tighter** than the step tolerance. With Frahan's equal tolerances, a noisy scan could stop with a small rotation left.
- **New: PCA normals.** Normals come from PCA of the k nearest neighbours. They are oriented toward a viewpoint, or by propagation along the neighbour graph (Hoppe et al. 1992, SIGGRAPH '92).
- **New: coarse alignment.** Candidates are the principal frames under the 24 proper axis permutations, plus the identity and a centre shift. Each gets 8 ICP iterations on a 3000-point sample, and the best trimmed RMS wins.
- **New: alignment from picked pairs** (Kabsch).
- **New: Hausdorff statistics.**

## Method

1. **Samples.**
   - A mesh contributes every vertex, with its area-weighted normal. Meshes under 300k vertices also contribute every face centre.
   - A point cloud contributes its points, with PCA normals of 16 neighbours.
   - A height field contributes every grid cell, with normals from the height gradient.
2. **Nearest neighbours.** `GridNN` answers exact nearest-neighbour and k-nearest-neighbour queries; see the header comment for the argument. The automatic cell is 2 sqrt(A / n), where A is the largest bounding-box face.
3. **Point-to-plane distance.** A point's distance to a surface is measured from the nearest sample to the tangent plane there. It is signed along that sample's normal, with + above or outside, and it never exceeds the point-to-point distance.
4. **ICP.** Chen and Medioni 1992 (point to plane) and Besl and McKay 1992 (point to point). Pairs are trimmed as in Chetverikov et al. 2002.
5. **Picked pairs.** 3 or more pairs give the least-squares rigid motion: Kabsch 1976, computed in Horn's quaternion form. Collinear picks are refused. ICP then refines the result.
6. **Comparison.** Distances are measured both ways (result to reference, and reference to result). Each direction reports max, mean, RMS, p95 and p99, plus the largest excursions above and below. Percentiles use numpy's linear interpolation. The symmetric Hausdorff distance is the larger directed maximum (Cignoni et al. 1998, Metro).
   - Reference samples the result does not cover are counted, not measured. A sample is covered when it lies within `cover` of the result (default 10 result sample spacings + 10 x tolerance) and projects within 3 spacings of the nearest result sample. This excludes faces a scan never saw and the slab under a relief.

## Limits

- **Distances are point to plane at the nearest sample, not exact point-to-triangle distances.** In sharp concave creases the plane of a nearby sample can read larger than the true distance. On the temple relief, milled vs design reads up to 0.19 mm below the design. The Z-map's own vertical check on the same 0.5 mm grid gives at most 0.046 mm below.
- **The maxima come from single samples.** They sit on steep walls and the panel rim, where a height-field scan has few samples. Read p95 and p99 with the maxima.
- **Rigid motion only.** No scale and no deformation.
- **Coarse alignment can pick a symmetric twin.** On a part with a symmetry, the coarse search can choose a symmetric pose. Use picked pairs there.
- **The GUI waits during long calls.** The Python binding holds the GIL during a C++ call. On about 1.5M samples, the studio waits a few seconds per comparison.

## Use

```python
from lithocam import scanreg
design = scanreg.load_surface("part.stl")
scan = scanreg.load_surface("scan.ply")              # STL, OBJ, PLY, GLB, XYZ, PTS, CSV, TXT
reg = scanreg.register(scan, design, "auto")         # or "pairs", pairs=[(scan_xyz, design_xyz), ...], or "icp"
res = scanreg.compare(scan.transformed(reg.T), design, tolerance=0.1)
scanreg.write_report("report.md", "Part 12", {"scan vs design": res}, reg)
```

Studio API and CLI:

```python
s = api.Session.open("station.lcs.json")
s.load_scan("scan.ply"); s.load_milled("run.npz")
s.register_scan("auto")                              # or "pairs", pairs=[...]
s.compare("scan", "design", tolerance=0.1)           # a, b in design | milled | scan
```

```sh
python -m lithocam.studio.api compare station.lcs.json scan.ply --milled run.npz --tol 0.1 --report report.md
```

## Check on the temple relief (no hardware, synthetic scan)

The script that produced these numbers is kept with the run outputs, outside the repository.

| Item | Source |
|---|---|
| Design | `examples/data/padma_relief.npz` on `examples/studio/temple_relief_kr120.lcs.json` |
| Milled | The KR120 Z-map run after step 11 |
| Scan | **Synthetic**, made from the milled surface: 40 % of the cells, 6 holes, Gaussian noise of sigma 0.03 mm per axis, then a known motion of 2.5 deg and (6, -4, 3) mm |

| Quantity | Value |
|---|---|
| Recovered motion error | 0.0008 deg and 0.035 mm at the relief centre (the scan has 0.03 mm noise) |
| Scan vs design | RMS 0.041 mm, p99 0.10 mm |
| Milled vs design | RMS 0.040 mm, p99 0.096 mm |
| Scan vs milled | RMS 0.042 mm, p99 0.099 mm |

## References

- Besl, P. J. and McKay, N. D. (1992). A method for registration of 3-D shapes. IEEE TPAMI 14(2). doi 10.1109/34.121791
- Chen, Y. and Medioni, G. (1992). Object modelling by registration of multiple range images. Image and Vision Computing 10(3). doi 10.1016/0262-8856(92)90066-C
- Chetverikov, D., Svirko, D., Stepanov, D. and Krsek, P. (2002). The trimmed iterative closest point algorithm. ICPR 2002. doi 10.1109/ICPR.2002.1047431
- Cignoni, P., Rocchini, C. and Scopigno, R. (1998). Metro: measuring error on simplified surfaces. Computer Graphics Forum 17(2). doi 10.1111/1467-8659.00236
- Kabsch, W. (1976). A solution for the best rotation to relate two sets of vectors. Acta Crystallographica A 32. doi 10.1107/S0567739476001873
- Horn, B. K. P. (1987). Closed-form solution of absolute orientation using unit quaternions. JOSA A 4(4). doi 10.1364/JOSAA.4.000629
- Hoppe, H., DeRose, T., Duchamp, T., McDonald, J. and Stuetzle, W. (1992). Surface reconstruction from unorganized points. SIGGRAPH '92.
- Low, K.-L. (2004). Linear least-squares optimization for point-to-plane ICP surface registration. UNC TR04-004.
