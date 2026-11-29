// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
// Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
//
// Scan registration and surface comparison: put a scan (or a simulated, milled surface) on the design and measure
// the deviation. Ported from Frahan's PointCloudIcp (src/Frahan.StonePack.Core/ScanIngest/PointCloudIcp.cs) and
// written out with lithocam's numpy reference (python/src/lithocam/surfcompare.py) as the oracle.
//
// Points, normals and meshes are flat arrays: (x0, y0, z0, x1, y1, z1, ...), in the units of the data (mm in
// lithocam). A rigid transform is a row-major 4x4 matrix: p' = R p + t, R in rows and columns 0..2, t in column 3.
//
// * GridNN: exact nearest neighbours on a hashed uniform grid (Frahan replaced a native kd-tree that
//   access-violated with this grid). A search of the 27 cells around the query is exact when the best distance is
//   at most the cell h (every other point is more than h away along some axis). Otherwise the search runs again on
//   the coarser grids (cells 2h, 4h, ... up to at most 64 occupied cells): best first from the coarsest cells down,
//   each cell's box distance bounding its points, so far queries are exact and do not scan whole coarse cells.
// * Normals: principal component of the k nearest neighbours (smallest eigenvector of the covariance), oriented
//   toward a viewpoint or, without one, consistently by propagation along the k-neighbour graph in order of normal
//   agreement (Hoppe et al. 1992, SIGGRAPH '92), the root at the highest point facing +z.
// * Distances: point to plane at the nearest sample, signed along that sample's normal (+ above or outside),
//   never more than the point-to-point distance.
// * ICP: trimmed point-to-plane ICP (Chen and Medioni 1992, doi 10.1016/0262-8856(92)90066-C; the small-angle
//   6x6 linearisation, solved by a pseudo-inverse so flat or symmetric patches give the minimum-norm step) or
//   point-to-point ICP (Besl and McKay 1992, doi 10.1109/34.121791) with the closed-form step of Horn 1987
//   (doi 10.1364/JOSAA.4.000629). Trimming drops the worst fraction of pairs by distance (Chetverikov et al. 2002,
//   doi 10.1109/ICPR.2002.1047431). Frahan's robustness choices are kept: a median (not mean) centre and an
//   interquantile extent for the far-apart pre-alignment, a unit-mismatch warning when the extents differ by more
//   than 5x (rigid ICP cannot fix a scale), tolerances relative to the extent, a point budget per scale and a
//   coarse-to-fine ladder (source voxels of extent/60, extent/200, then full resolution).
// * Coarse alignment: the principal frames of both clouds under the 24 proper axis permutations (plus identity
//   and a centre shift), each refined by a few ICP iterations on a sample, best by trimmed point-to-point RMS;
//   or the least-squares rigid motion of 3+ picked point pairs (Kabsch 1976, doi 10.1107/S0567739476001873,
//   computed with Horn's quaternion form).
// * Hausdorff: directed distances both ways with max, mean, RMS, 95th and 99th percentiles and the largest
//   signed excursions above and below; the symmetric Hausdorff distance is the larger directed maximum (Cignoni
//   et al. 1998, Metro, doi 10.1111/1467-8659.00236).
//
// Bad input (sizes not a multiple of 3, empty clouds, fewer than 3 pairs, collinear pairs) raises
// std::invalid_argument.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace lithocam {

using Mat4 = std::array<double, 16>;

Mat4 identity4();
// Rigid transform from a rotation vector (axis * angle, radians; Rodrigues) and a translation.
Mat4 rigid_from_rotvec(double rx, double ry, double rz, double tx, double ty, double tz);
Mat4 compose(const Mat4& a, const Mat4& b);   // a * b (b first)
Mat4 inverse_rigid(const Mat4& t);
double rotation_angle_deg(const Mat4& t);      // angle of the rotation part
double translation_norm(const Mat4& t);
std::vector<double> transform_points(const Mat4& t, const std::vector<double>& points);
std::vector<double> transform_normals(const Mat4& t, const std::vector<double>& normals);

struct NNHit {
    int index = -1;            // -1 only for an empty grid
    double d2 = 0.0;           // squared distance
};

struct NNResult {
    std::vector<int> index;
    std::vector<double> distance;   // Euclidean
};

class GridNN {
public:
    // points: flat xyz. cell <= 0: automatic, 2 sqrt(A / n) with A the largest face of the bounding box (about
    // twice the sample spacing of a scanned surface).
    GridNN(std::vector<double> points, double cell);
    std::size_t size() const { return pts_.size() / 3; }
    double cell() const { return levels_.empty() ? 0.0 : levels_[0].h; }
    int levels() const { return static_cast<int>(levels_.size()); }
    const std::vector<double>& points() const { return pts_; }
    NNHit nearest(double x, double y, double z) const;
    // The k nearest points, closest first (fewer when the grid holds fewer).
    std::vector<int> knn(double x, double y, double z, int k) const;

private:
    struct Level {
        double h = 1.0;
        std::vector<std::uint64_t> keys;      // occupied cells (Morton codes), sorted
        std::vector<std::uint32_t> start;     // keys.size() + 1 offsets of their points in order_
    };
    std::vector<double> pts_;
    std::vector<std::uint32_t> order_;        // point indices in Morton order of their level-0 cell
    std::vector<double> sorted_;              // the points in that order
    double ox_ = 0, oy_ = 0, oz_ = 0;         // grid origin (min corner minus a margin)
    std::vector<Level> levels_;
    static constexpr std::uint64_t kEmpty = ~std::uint64_t{0};
    std::vector<std::uint64_t> hkeys_;       // hash of the level-0 cells: Morton code -> cell
    std::vector<std::uint32_t> hval_;
    int hbits_ = 1;
    long cell0(std::uint64_t key) const;
    // best: max-heap of (squared distance, index), at most k entries
    double bound2(const Level& L, std::uint64_t key, double x, double y, double z) const;
    void scan(const Level& L, std::size_t c, double x, double y, double z, std::vector<std::pair<double, int>>& best,
              std::size_t k, const std::int64_t* skip) const;
    bool block(double x, double y, double z, std::vector<std::pair<double, int>>& best, std::size_t k) const;
    void descend(double x, double y, double z, std::vector<std::pair<double, int>>& best, std::size_t k) const;
};

NNResult nearest_all(const GridNN& grid, const std::vector<double>& queries);
NNResult brute_force_nearest(const std::vector<double>& points, const std::vector<double>& queries);

// Unit normals by PCA of the k nearest neighbours. viewpoint: 3 values to orient every normal toward that point;
// empty: consistent orientation by propagation (see the file comment).
std::vector<double> estimate_normals(const std::vector<double>& points, int k, const std::vector<double>& viewpoint);
// Area-weighted unit vertex normals of a triangle mesh (vertices flat xyz, triangles 3 indices each).
std::vector<double> mesh_vertex_normals(const std::vector<double>& vertices, const std::vector<int>& triangles);

std::vector<double> voxel_downsample(const std::vector<double>& points, double voxel);
std::vector<double> median_center(const std::vector<double>& points);

struct SurfaceDistances {
    std::vector<double> signed_distance;     // along the target normal at the nearest sample
    std::vector<double> unsigned_distance;   // point to plane (plane = true) or point to point
    std::vector<int> index;                  // nearest target sample
};

SurfaceDistances surface_distances(const std::vector<double>& points, const GridNN& target,
                                   const std::vector<double>& target_normals, bool plane);

struct DeviationStats {
    double max = 0, mean = 0, rms = 0, p95 = 0, p99 = 0;
    double max_above = 0, max_below = 0;     // largest positive signed value, largest negative one negated
    long n = 0;
};

// Percentiles by linear interpolation between order statistics (numpy's default).
DeviationStats deviation_stats(const std::vector<double>& unsigned_distance, const std::vector<double>& signed_distance);

struct HausdorffResult {
    DeviationStats a_to_b, b_to_a;
    double hausdorff = 0;
    std::vector<double> signed_a_to_b;   // per point of A, + where A is above B
    std::vector<double> signed_b_to_a;   // per point of B, + where A is above B (sign flipped to match)
};

// A: the result (scan or milled), B: the design; both with unit normals.
HausdorffResult hausdorff(const std::vector<double>& a, const std::vector<double>& a_normals,
                          const std::vector<double>& b, const std::vector<double>& b_normals);

struct IcpParams {
    int max_iterations = 50;        // per scale
    double trim_fraction = 0.1;     // worst pairs dropped per iteration, by distance (0 keeps all)
    int max_points = 60000;         // source points per scale (uniform stride above it)
    bool point_to_plane = true;     // false: point to point with Horn's closed form
    double translation_tol = 0.0;   // step and RMS-plateau tolerance; 0: extent * 1e-6
    double rotation_tol_deg = 1e-3;
    bool multiscale = true;         // source voxel ladder extent/60, extent/200, full
    bool prealign = true;           // median-centre shift when the clouds are far apart (identity start only)
};

struct IcpResult {
    Mat4 transform{};               // source moved by it lies on the target
    double rms_before = 0;          // trimmed residual RMS at the initial transform (final-scale sample)
    double rms_after = 0;           // the same at the result
    int iterations = 0;
    bool converged = false;
    long pairs = 0;                 // pairs kept in the last iteration
    double translation = 0;         // |t| of the result
    double rotation_deg = 0;        // rotation angle of the result
    std::string diagnostics;        // unit-mismatch and pre-alignment notes
    std::vector<double> history;    // trimmed RMS per iteration
};

IcpResult icp(const std::vector<double>& source, const GridNN& target, const std::vector<double>& target_normals,
              const Mat4& initial, const IcpParams& params);

struct CoarseResult {
    Mat4 transform{};
    double score = 0;               // trimmed point-to-point RMS after the short refinement
    int candidate = 0;              // 0 identity, 1 centre shift, 2.. PCA frames
    int candidates = 0;
};

CoarseResult coarse_align(const std::vector<double>& source, const GridNN& target,
                          const std::vector<double>& target_normals, int iterations, int samples);

// Least-squares rigid motion taking `from` onto `to` (3+ pairs, not collinear).
Mat4 kabsch(const std::vector<double>& from, const std::vector<double>& to);

}  // namespace lithocam
