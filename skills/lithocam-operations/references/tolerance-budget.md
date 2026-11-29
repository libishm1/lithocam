# Tolerance budget (large models)

Source: docs/TOLERANCE.md, implemented in `python/src/lithocam/studio/tolerance.py` (opt-in, tested). No program
uses a profile unless asked. Suggested values are labelled as suggested; none was measured on a lithocam cell.

## The rule

T is the dimensional accuracy the cell achieves at a stage, in mm. k independent compute contributions of size e
grow the error to sqrt(T^2 + k e^2). To allow growth by a fraction delta:

    e = T sqrt(((1 + delta)^2 - 1) / k)

The defaults are k = 2 (part mesh and posted path) and delta = 0.10, so e = 0.324 T. From this:

- `chord_tol = e`;
- the step `tolerance = e/2`, rounded down to 0.001 mm.

## Kinds

| Kind | Quantities | Treatment |
|---|---|---|
| Quality, derived | chord tolerance (statue_finish5, statue_rest), path simplification | written into the steps by `apply_to_station` |
| Quality, floor | scallop, rest-ladder leftover, coverage threshold | reported when finer than T: a cusp below T is not achievable |
| Quality, reported | part mesh decimation | reported when above e |
| Measurement | voxel and Z-map cell | claims of at least one cell |
| Safety | link guard, collision pieces, link sampling, clearance field | never derived. A coarser check needs a tighter threshold (`check_resolution`) |
| Integrity | Cartesian read-back | fixed: 0.01 mm and 0.01 deg. It checks the post, not the machining |

## Calls

- `tolerance.budget_share(T, delta=0.10, k=2)` returns e.
- `tolerance.apply_to_station(station_dict, profile)` returns the new station dict and a change list.
- `tolerance.report(station_dict, profile, decimate_mm=None)` returns the findings.
- `tolerance.check_resolution(tol, h, r)` gives the sphere threshold for a sampled check.

Rules for an agent:

- T is the owner's number. Ask for it; do not pick one.
- Safety tolerances are never loosened to save time.
- The posted-chord gate (CHORD_GOUGE) evaluates every posted move exactly. A coarser chord tolerance allows gouges
  up to the new limit, so tell the owner when a profile coarsens it.
