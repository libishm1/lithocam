// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Z-map stock simulation (milling kernel M5, 3-axis): the stock is a height field on a regular xy grid; each
// cutter move lowers every cell to the cutter's swept lower envelope.
//
// Swept envelope of a linear move a -> b at a cell centre (x, y): min over t in [0, 1] of
//     g(t) = tip_z(t) + f(dist((x, y), p(t)))     for dist <= R,
// where p(t) moves linearly and f is the cutter profile (dropcutter.hpp). tip_z is linear and f(dist(t)) is convex
// (f convex nondecreasing, dist convex in t), so g is convex on the part [lo, hi] of the move whose disc covers the
// cell. With v the xy arc length from the point of closest approach, e the closest xy distance and m = dz / |dxy|
// the move's slope, g = const + m v + f(sqrt(v^2 + e^2)), and the minimum has a closed form (the stationary point
// clamped to [lo, hi]; exact because g is convex) for
//   a vertical move (no xy motion):  an end of the move;
//   a horizontal move (dz = 0):      the point of closest approach, any cutter (f nondecreasing);
//   flat:                            an end of the move (g is linear);
//   ball:                            v* = -m rho / sqrt(1 + m^2), rho^2 = R^2 - e^2 (stationary point of
//                                    m v - sqrt(rho^2 - v^2));
//   cone (f = k d, k = cot(half angle)):  v* = -m e / sqrt(k^2 - m^2) when |m| < k, else an end.
// Bull and profile cutters on a sloped move use a golden-section search that stops once the lowest value found is
// within the map's height tolerance (zmap_tolerance) of a lower bound of g on the bracket. The bound comes from
// convexity: outside two sample points a convex function lies on or above their secant line. The cell is therefore
// never more than the tolerance above the exact envelope and never below it (up to rounding).
//
// target_heights gives the highest mesh point straight above-or-below each cell centre (a vertical ray), so
// stock - target is the leftover material (positive) or a gouge (negative) at each cell.
#pragma once

#include <string>
#include <vector>

#include "lithocam/dropcutter.hpp"
#include "lithocam/pathdrop.hpp"

namespace lithocam {

struct ZMap {
    double x0 = 0, y0 = 0, cell = 1;   // centre of cell (0, 0) and spacing
    int nx = 0, ny = 0;
    std::vector<double> z;             // row-major, index j * nx + i
    double tol = 0;                    // requested height accuracy of the envelope search (model units);
                                       // <= 0: kZMapTolFraction * cell (see zmap_tolerance)

    double& at(int i, int j) { return z[static_cast<std::size_t>(j) * nx + i]; }
    double at(int i, int j) const { return z[static_cast<std::size_t>(j) * nx + i]; }
    double cx(int i) const { return x0 + i * cell; }
    double cy(int j) const { return y0 + j * cell; }
};

// Grid size limits. Cell indices are int, and zmap_mesh numbers its vertices with int (nx * ny top vertices, a
// boundary ring of at most 2 (nx + ny), one centre): with nx * ny <= 2^30 and nx, ny <= 2^28 every index stays
// below 2^31 - 1. 2^30 heights take 8 GiB.
inline constexpr long long kZMapMaxCells = 1LL << 30;
inline constexpr long long kZMapMaxSide = 1LL << 28;

// Flat stock of height z_top over [xmin, xmax] x [ymin, ymax]: nx = floor((xmax - xmin) / cell) + 1 columns,
// ny likewise. Throws std::invalid_argument (the message names the argument and its value) unless every number is
// finite, cell > 0, xmax >= xmin, ymax >= ymin, and the grid is within kZMapMaxSide and kZMapMaxCells.
ZMap make_stock(double xmin, double xmax, double ymin, double ymax, double cell, double z_top);

// Throws std::invalid_argument unless `stock` is a grid make_stock could have made: x0, y0 finite, cell finite and
// > 0, tol finite, 0 <= nx, ny within the limits above, z.size() == nx * ny. Every function below that takes a ZMap
// runs this check first (a ZMap is a plain struct: its fields can be set from Python), and the cutting functions
// also check the cutter's numbers and that each CL point they use is finite.
void validate_zmap(const ZMap& stock, const char* fn = "validate_zmap");

// Default height tolerance of the envelope search as a fraction of the cell spacing: 1e-6 (0.5 nm on a 0.5 mm map),
// far below the map's own discretisation error (a cell reports the envelope at its centre only).
inline constexpr double kZMapTolFraction = 1e-6;

// The height tolerance cut_move uses on this map: stock.tol when positive, else kZMapTolFraction * stock.cell.
double zmap_tolerance(const ZMap& stock);

// Lower the stock by one linear cutter move between two CL points (tips).
void cut_move(ZMap& stock, const Cutter& cutter, const CLPoint& a, const CLPoint& b);

// The kernel before 2026-11-15, kept as the oracle of the differential tests: a golden-section search on every
// covered cell, stopped at a bracket of 1e-14 in t (or 80 iterations). Same contract as cut_move.
void cut_move_reference(ZMap& stock, const Cutter& cutter, const CLPoint& a, const CLPoint& b);

// Lower the stock along every pass (consecutive points joined by linear moves; points without contact skipped).
void cut_passes(ZMap& stock, const Cutter& cutter, const std::vector<std::vector<CLPoint>>& passes);

// cut_passes on `threads` workers (<= 0: one per logical CPU). Each worker owns a fixed band of rows and applies
// every move to its band only; a cell's result is the minimum over the same per-move values in the same order,
// so the stock is bit for bit the one cut_passes gives, for any thread count. Throws std::invalid_argument for a
// disc cutter (no rotational profile) before any work.
void cut_passes_threaded(ZMap& stock, const Cutter& cutter, const std::vector<std::vector<CLPoint>>& passes,
                         int threads);

// Work counters of the Z-map kernels (process wide, relaxed atomics; for benchmarks): moves, cells inside the
// moves' bounding boxes (scanned), cells the cutter's disc covers (touched), touched cells settled by a closed
// form, g(t) evaluations, golden-section iterations.
struct ZMapCounters {
    unsigned long long moves = 0, cells_scanned = 0, cells_touched = 0, closed_form_cells = 0, g_evals = 0,
                       golden_iterations = 0;
};
ZMapCounters zmap_counters();
void reset_zmap_counters();

// Highest mesh z on the vertical through each cell centre of `grid` (NaN where no triangle covers the cell).
ZMap target_heights(const TriMesh& mesh, const ZMap& grid);

struct ZStats {
    double min_dev, max_dev, mean_dev;  // stock - target over covered cells
    long cells;
};

ZStats deviation(const ZMap& stock, const ZMap& target, double xmin, double xmax, double ymin, double ymax);

// Watertight triangle mesh of the stock: the height field as the top (two triangles per grid square, vertices at
// cell centres), vertical walls around the boundary, and a flat bottom at z_bottom (below every height).
// Outward orientation; every edge is shared by exactly two triangles.
struct StockMesh {
    std::vector<P3> vertices;
    std::vector<int> triangles;   // 3 indices per triangle
};

StockMesh zmap_mesh(const ZMap& stock, double z_bottom);

// Volume of a closed, outward-oriented triangle mesh (divergence theorem).
double mesh_volume(const StockMesh& mesh);

// Binary STL. Returns false when the file cannot be written.
bool write_stl(const StockMesh& mesh, const std::string& path);

}  // namespace lithocam
