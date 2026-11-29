// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Path drop-cutter (milling kernel M3): cutter-location (CL) points along lines over a mesh.
//
// adaptive_line samples the drop-cutter height along a straight xy segment, starting from a uniform pass at
// `max_step`, and keeps subdividing an interval (at its midpoint) until two tests pass:
//   probes:      the height at the midpoint and quarter points differs from the chord (the straight line between
//                the interval's ends) by at most `tol`, either side;
//   certificate: an upper bound of the CL height minus the chord, over the whole chord, is at most `tol`. The
//                bound uses that each triangle's drop-cutter height is concave along a line where it is defined
//                (the profile is convex): per triangle, secant lines through samples along the chord and caps
//                bound it from above, with more samples where a bound is above `tol` (pathdrop.cpp, gouge_ok).
// So every kept chord lies at most `tol` below the CL surface (the gouge side), up to rounding, and the probes see
// it within `tol` above the surface at t = 1/4, 1/2, 3/4 (the side that leaves stock; not bounded between them).
// Exceptions, where an interval is kept without the tests:
//   a change of contact (a point with no triangle under the cutter, whose z is `floor`): refined to `min_step`;
//   min_step / 1000 or 60 halvings: refinement stops. Where the CL height jumps (a flat cutter passing a vertical
//   wall) no chord meets the tolerance; the kept points on the two sides of the jump are then at most
//   min_step / 1000 apart in xy. Where the height rises like a square root (a ball meeting a sharp edge), the
//   tests pass above that length for the usual tolerances (tol 0.01, ball radius 3: chords of about 3e-5).
//
// Arguments: every number finite; max_step, min_step, tol and stepover > 0; xmax >= xmin and ymax >= ymin; the
// cutter's radius > 0 (Bull corner in [0, radius], Cone half angle in (0, pi/2), Disc thickness > 0); at most
// kPathMaxSamples first-pass samples per line and passes per zig-zag. Otherwise std::invalid_argument, whose message
// names the argument and its value.
//
// zigzag lays parallel lines along x over a rectangle, `stepover` apart, alternating direction. For a ball cutter
// the stepover can come from the verified scallop bound: max_stepover(R, h) (lithocam/scallop.hpp), exact on a
// flat floor.
#pragma once

#include <vector>

#include "lithocam/dropcutter.hpp"

namespace lithocam {

struct CLPoint {
    double x, y, z;
    bool contact;   // false where no triangle lies under the cutter (z is then the `floor` value)
};

// Limit of first-pass samples per line (ceil(length / max_step)) and of zig-zag passes: the counts are int.
inline constexpr long long kPathMaxSamples = 1LL << 30;

struct PathParams {
    double max_step = 1.0;    // uniform first pass, model units
    double min_step = 0.01;   // stop subdividing below this
    double tol = 0.005;       // allowed deviation of the straight run from the CL surface
    double floor = 0.0;       // z used where nothing is under the cutter
};

std::vector<CLPoint> adaptive_line(const Cutter& cutter, const TriMesh& mesh, double x0, double y0, double x1,
                                   double y1, const PathParams& p);

// Zig-zag raster over [xmin, xmax] x [ymin, ymax] with lines along x; returns one CL polyline per pass.
std::vector<std::vector<CLPoint>> zigzag(const Cutter& cutter, const TriMesh& mesh, double xmin, double xmax,
                                         double ymin, double ymax, double stepover, const PathParams& p);

// zigzag with the passes computed on `threads` workers (<= 0: one per logical CPU; each pass is one adaptive_line,
// independent of the others, with a per-worker query scratch). The passes are those of zigzag, bit for bit, for any
// thread count.
std::vector<std::vector<CLPoint>> zigzag_threaded(const Cutter& cutter, const TriMesh& mesh, double xmin, double xmax,
                                                  double ymin, double ymax, double stepover, const PathParams& p,
                                                  int threads);

}  // namespace lithocam
