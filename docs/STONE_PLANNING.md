# Stone planning

What to cut out of a bench or a block, and in which order, before any tool path: joint and vein sets from a scan,
fracture-avoiding block patterns, fracture-following wire-saw sequences, slab and billet plans, nesting parts on a
slab, and whether a freed piece stays put. Code: `python/src/lithocam/stoneplan/`, the C++ joint-set kernel
`include/lithocam/discontinuity.hpp`, Lean `lean/Lithocam/{Clip,Nfp,JointSets,Guillotine,Equilibrium,DipDirection}.lean`.

Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author. Each ported file says so in its
header. Status: tests and parity checks pass; nothing here is visually validated in the studio yet.

## Modules

| module | does | follows |
|---|---|---|
| `orientation` | dip, dip direction, strike, pole; Markland / Hoek-Bray / Goodman-Bray kinematic screen | Markland 1972; Hoek and Bray 1981; Goodman and Bray 1976 (books and reports, no DOI) |
| `joints` + `discontinuity.hpp` | per-point PCA normals, FACETS region growing, Watson mean-shift joint sets, Fisher statistics, ISRM spacing | Pauly et al. 2002 doi:10.1109/VISUAL.2002.1183771; Dewez et al. 2016 doi:10.5194/isprs-archives-XLI-B5-799-2016; Riquelme et al. 2014 doi:10.1016/j.cageo.2014.03.014 |
| `guillotine` | fracture-bounded slabs, then staged bed / strip / cross wire cuts; separability, cut area, saw passes | Gilmore and Gomory 1965 doi:10.1287/opre.13.1.94; Jalalian et al. 2023 doi:10.1038/s41598-023-49633-w |
| `blockcut` | BlockCutOpt yaw / tilt / shift sweep of a block grid against fracture triangles; RecoveryCascade | Elkarmoty et al. 2020 doi:10.1016/j.resourpol.2020.101761; Cherri et al. 2009 doi:10.1016/j.ejor.2008.04.039 |
| `polyhedron` | convex polyhedron half-space clip, H-representation | Shao et al. 2022 doi:10.3390/pr10040695; Zhang et al. 2024 doi:10.1016/j.advengsoft.2024.103762 |
| `slabs` | slab and billet plans, plane and finite-fracture splitting of convex blocks | Goodman and Shi 1985, Block Theory (book); Sutherland and Hodgman 1974 doi:10.1145/360767.360802 |
| `nest` | hole-aware exact-NFP bottom-left fill, part-in-hole nesting, kerf spacing | Burke et al. 2006 doi:10.1287/opre.1060.0293; Bennell and Oliveira 2008 doi:10.1016/j.ejor.2006.11.038 |
| `equilibrium` | rigid-block equilibrium with an inscribed friction pyramid (RBE), coupled CRA certificate | Livesley 1978 doi:10.1002/nme.1620121207; Kao et al. 2022 doi:10.1016/j.cad.2022.103216; Stellato et al. 2020 doi:10.1007/s12532-020-00179-2 |

## The dip-direction fix (180 degrees)

Frame x east, y north, z up. The dip direction is the azimuth of the steepest DOWNWARD line of the plane. For the
upward normal n = (sin d sin a, sin d cos a, cos d) the down-dip line (cos d sin a, cos d cos a, -sin d) lies in the
plane and points to azimuth a (Lean `Lithocam.downdip_orthogonal`, `plan_parts_share_azimuth`). The downward pole
-n points to a + 180 (`pole_plan_opposite`): that is the pole TREND.

Frahan v0.1.0-0.1.2 folded the normal to the lower hemisphere and returned `atan2(nx, ny)` of the downward pole, so
every reported dip direction was the pole trend, 180 degrees off. A plane dipping 30 degrees toward east came out as
30/270. The same convention was inverted in `NormalFromDipDipDir` and in `KinematicAnalysis.LowerHemisphereNormal`, so
scan-to-scan round trips agreed while field (compass) dip directions met the wrong normals. lithocam returns
`atan2(-px, -py)` of the downward pole and builds the pole as `(-sin d sin a, -sin d cos a, -cos d)`. Pinned by
`test_plane_dipping_30_toward_east_is_030_090` (Python) and case 1 of `tests/test_discontinuity.cpp`.

Fix for Frahan (same three places):
- `OrientationMath.DipDipDir`: `dipdir = (Math.Atan2(-n.X, -n.Y) * R2D + 360.0) % 360.0`.
- `OrientationMath.NormalFromDipDipDir` and `KinematicAnalysis.LowerHemisphereNormal`:
  `x = -s * sin(dd)`, `y = -s * cos(dd)`, `z = -cos(dip)`.
- `frahan_discontinuity_worker.cpp` `dipDir`: `dd = atan2(-n.x, -n.y)`.
Note: `KinematicAnalysisTests.Intersection_SymmetricPlanes` expects trend 270 for a horizontal line; after the fix the
cross product gives 090 (a horizontal line has both trends; lithocam reports [0, 180)).

## Friction

`equilibrium` has no default friction coefficient. Pass `mu`, or call `sourced_friction(material)`, which reads a
friction row from `lithocam.materials_mechanics` (the low end of the range, conservative) and returns None when no
row exists. `Session.piece_equilibrium` refuses without either. `materials_mechanics` item 7 holds saw-cut friction rows:
calcarenite tilt tests (Rabat et al. 2022, doi:10.1007/s10064-022-02687-y, low end 0.394 saturated) and a granite
saw-cut triaxial row (Muhl et al. 2026, low end 0.45, at 30-55 MPa: a much higher normal stress than a freed piece on
a kerf). The API reports which row it used.

## Studio and API

Catalogue (category Stone, status partial): `slab_plan`, `guillotine_plan`, `block_cut_plan`, `nest_slab`. In a
program they post a comment. `Session.plan(step, **params)` runs one on the stock box and returns the plan drawn as
moves (cut faces, saw passes, outlines) and the numbers. They are not in `cam.GENERATORS`: the program runner would
simulate the drawing as material removal. Also `Session.joint_sets`, `Session.kinematic_screen`,
`Session.piece_equilibrium`. Example: `examples/stone_planning.py` (synthetic data only).

## Parity with Frahan

On the synthetic inputs of the tests, run against the author's numpy twins (pyfrahan `pack.py`, `pack_evolved.py`,
`pack_guillotine.py`): BlockCutOpt intact count, pose, recovery and evaluation count identical; RecoveryCascade tier
counts, routed, residual and recovery identical; staged guillotine blocks, volume, cut area, planes and separability
identical. The C# test expectations (SlabCutter, FractureCutter, QuarryBridge billets, RecoveryCascade properties,
CRA two-box / cantilever / H-model, Clip and Hrep properties) are ported as tests.

## Known limits

- `nest`: Python on pyclipper (Clipper 6.4, Boost licence; optional dependency), not the C++ Clipper2 kernel. The
  rectangle shelf fast path, the native batched NFP lane and boundary-hug mode are not ported. An exact-size fit (part
  as tall as the sheet) has a degenerate inner-fit region and is not placed.
- `joints`: ISRM spacing is extent / joints with a gap threshold of max(8 x median gap, 2 x point spacing); when every
  joint is a single facet the threshold merges them and the spacing equals the extent. The Python region growing is
  pure Python (fine to about 1e5 points); the C++ kernel has no Python binding yet.
- `guillotine`: the parity ray now counts a crossing height once (pyfrahan counted every triangle at a shared edge and
  rejected such points); identical on the parity input.
- `equilibrium`: dense solvers, sized for a few blocks; a load that needs tension makes the friction-pyramid set
  empty and is reported "infeasible" by an LP (scipy HiGHS) before the QP. Interfaces are found between convex
  blocks only; freed voxel pieces from `offcut` need a contact-polygon extraction that is not built.
- `blockcut`: brute-force sweep (numpy); a large region with a fine sweep is slow.
