// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Conservative distance field of a part made of convex pieces, and proofs of clearance for capsules (a tool stack,
// robot links) against it. Used as a prefilter in front of Tesseract: a pose is declared free of the part only when
// the field proves it; everything else goes to the exact contact test. See docs/COLLISION.md.
//
// Solid. S = union of the convex pieces P_k (the collision geometry the cell checks: relief tiles, statue cells).
// Each piece is given by its vertices V_k and a set of unit directions N_k (the hull's face normals, both signs,
// and the six axes); h_k(n) = max over v in V_k of n.v. P_k = conv(V_k) lies in every half space n.x <= h_k(n), so
//     dist(x, P_k) >= max over n in N_k of (n.x - h_k(n))                                              (1)
// for ANY direction set (equality when N_k holds all outward face normals).
//
// Grid. Nodes g = origin + cell * (i, j, k). A node is MARKED when the right side of (1) is <= cell * sqrt(3) / 2
// for some piece. Every point x of S lies in the cube of side `cell` around some node g (|x - g| <= cell sqrt(3)/2),
// and then dist(g, P_k) <= cell sqrt(3)/2, so g is marked: every point of S is within cell sqrt(3)/2 of a marked
// node. D(x) = distance from x to the nearest marked node is computed exactly at the nodes (separable squared
// Euclidean distance transform, Felzenszwalb and Huttenlocher 2012) and stored rounded down to float. Hence
//     dist(x, S) >= D(x) - cell sqrt(3)/2.                                                               (2)
// D is 1-Lipschitz, so with trilinear weights w_c and fractional coordinates t of x in its cell,
//     D(x) >= sum_c w_c D(g_c) - cell * sqrt(sum_axes t (1 - t))                                       (3)
// (D(x) >= D(g_c) - |x - g_c| for each corner; the weighted mean of |x - g_c| is at most the root of the weighted
// mean of |x - g_c|^2 = cell^2 sum t (1 - t)). lower_bound(x) = (3) - cell sqrt(3)/2 - eps, and outside the grid the
// distance to the pieces' bounding box. The total error is at most cell * sqrt(3) + eps.
//
// Capsule proof (sphere tracing, Hart 1996). A capsule (segment a b, radius r) is free with margin m when every
// point y of the segment has dist(y, S) >= r + m (m > 0). Walk the segment: at x let c = lower_bound(x) - r - m.
// If c > 0, every y with |x - y| <= c has dist(y, S) >= lower_bound(x) - |x - y| >= r + m (1-Lipschitz), so the
// walk advances by c and the balls of radius c around the visited points cover the segment. c below a minimum step
// (a fraction of the cell) or too many steps: not proven.
//
// Swept capsule (the convex hull of a capsule at two poses, Tesseract's continuous check model): with axis ends
// a0 a1 at pose A and b0 b1 at pose B, conv(a0, a1, b0, b1) lies within D/2 of the midpoint segment
// m0 = (a0 + b0)/2, m1 = (a1 + b1)/2, D = max(|a0 - b0|, |a1 - b1|) (each of the four corners is within D/2 of
// m0 m1 and the capsule of radius D/2 around m0 m1 is convex). So the swept hull of the capsule (radius r) lies in
// the capsule (m0 m1, r + D/2), which is proven as above.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace lithocam {

struct PartField {
    double cell = 0;              // node spacing (model units, mm in lithocam)
    double eps = 0;               // extra safety subtracted from every bound
    double origin[3] = {0, 0, 0}; // node (0, 0, 0)
    int n[3] = {0, 0, 0};         // nodes per axis
    double box_lo[3] = {0, 0, 0}, box_hi[3] = {0, 0, 0};   // bounding box of all piece vertices
    std::vector<float> dist;      // D at the nodes, rounded down; index (k * n[1] + j) * n[0] + i
    std::size_t marked = 0;       // marked nodes
    std::size_t pieces = 0;
    // A lower bound of the distance from (x, y, z) to the solid; <= 0 means not proven outside.
    double lower_bound(const double* p) const;
    // cell * sqrt(3) + eps: the largest amount by which lower_bound can be below the true distance.
    double error_bound() const;
};

struct FieldParams {
    double cell = 2.0;            // requested node spacing
    double pad = 40.0;            // grid margin around the pieces' bounding box
    double eps = 1e-3;            // extra safety
    std::size_t max_nodes = 48000000;   // the spacing grows by 1.25 until the grid fits
};

// verts: all piece vertices (x, y, z) back to back; vert_off[k] .. vert_off[k + 1] are piece k's.
// faces: Tesseract face lists (count, i0, ..., i_{count-1}, count, ...) of each piece back to back, vertex indices
// local to the piece; face_off[k] .. face_off[k + 1] delimit piece k's list (may be empty: axes only).
// Exact squared Euclidean distance transform in place of a float32 grid, x fastest (index i + nx*(j + ny*k)), over all three axes
// (Felzenszwalb and Huttenlocher lower envelope per line, threaded over lines). Values at or above 5e29 count as infinite.
void edt_sq_3d(float* data, std::size_t nx, std::size_t ny, std::size_t nz, int threads = 0);

// The stone guard's trilinear lower bound (python/src/lithocam/studio/stock_guard.py, StockModel._grid_bound) at the
// points P (n, 3) on the float32 node grid g (shape[0], shape[1], shape[2], C order, origin og, spacing cell) with
// the hot cells hot (shape - 1 per axis, C order, 0 or 1): for a point whose cell lies in the grid, inside[k] = 1 and
// out[k] = -h in a hot cell, else the trilinear value less cell * sqrt(sum t (1 - t)), computed with the numpy code's
// operations in its order (the same doubles); inside[k] = 0 and out[k] = 0 otherwise (the caller reads those).
// Threaded over the points (disjoint outputs: the same bytes for every thread count).
void stone_grid_bound(const double* P, std::size_t n, const float* g, const std::uint8_t* hot,
                      const std::int64_t shape[3], const double og[3], double cell, double h, double* out,
                      std::uint8_t* inside, int threads = 0);

// The stone nodes of a voxel stock by blocks (stock_guard._stone_blocks): has0 (m0, blocks of b0 nodes per side)
// and has1 (m1, blocks of b1 = b0 / 2^k) flag the blocks holding a stone node; nodes (int32 x3 grid indices) are
// ordered by fine block, start[L] .. start[L + 1] the nodes of fine block L.
struct CylinderGrid {
    double origin[3] = {0, 0, 0};
    double cell = 1.0;
    std::int64_t shape[3] = {0, 0, 0};
    std::int64_t b0 = 4, b1 = 2;
    std::int64_t m0[3] = {0, 0, 0}, m1[3] = {0, 0, 0};
    const std::uint8_t* has0 = nullptr;
    const std::uint8_t* has1 = nullptr;
    const std::int32_t* nodes = nullptr;
    const std::int64_t* start = nullptr;
};

// Candidate nodes of the stone guard's exact cylinder read (stock_guard.cylinder_gaps): per cylinder j (tip, unit
// axis, radius r, t in [t0, t1], node box [box[6j..6j+2], box[6j+3..6j+5]) ), the stone nodes of the box that may
// be asked or least: blocks culled as cylinder_gaps does (d(centre) - hd > U + h + eps, U the least d(centre) + hd of
// the blocks wholly in the box), then nodes with d - h > dmin + eps left out (d - h >= dmin for every node left
// out, eps far above the rounding). A distance that is not a number keeps every node of the box. count[j] nodes per
// cylinder, nodes (3 per node) in cylinder order. Threaded over the cylinders; the output does not depend on it.
void cylinder_candidates(const CylinderGrid& grid, std::size_t n, const double* tips, const double* axes,
                         const double* r, const double* t0, const double* t1, const std::int64_t* box, double h,
                         double eps, std::vector<std::int64_t>& count, std::vector<std::int32_t>& nodes,
                         int threads = 0);

PartField build_part_field(const double* verts, const std::int64_t* vert_off, const std::int32_t* faces,
                           const std::int64_t* face_off, std::size_t npieces, const FieldParams& params,
                           int threads = 0);

// A capsule in the frame of link `link`: segment a b, radius r.
struct Capsule {
    int link = 0;
    double a[3] = {0, 0, 0}, b[3] = {0, 0, 0};
    double r = 0;
};

struct FieldCounters {
    unsigned long long poses = 0, proven = 0, capsules = 0, lookups = 0;
};
FieldCounters field_counters();
void reset_field_counters();

// Capsule proof: true when the segment a b with radius r has clearance >= r + margin everywhere (see above).
// clearance (optional): a certified lower bound of (distance to the solid) - r over the whole capsule (>= margin
// when proven; -inf when not). Asking for it halves the walk's steps.
bool capsule_free(const PartField& f, const double* a, const double* b, double r, double margin,
                  unsigned long long* lookups = nullptr, double* clearance = nullptr);

// Batch interface (also the contract of a future GPU backend, docs/COLLISION.md): capsules as a flat (k, 8) array,
// the field as a dense float32 grid, results as a mask plus an optional clearance per pose.
// X: per pose and link a 3x4 row-major transform (link frame -> field frame), N x L x 12. out[i] = 1 when every
// capsule is proven free at pose i, else 0. clear[i] (optional): min over the capsules of their certified clearance
// (distance - r), -inf when not proven. Poses in parallel on `threads` (<= 0: all CPUs).
void field_check_poses(const PartField& f, const Capsule* caps, std::size_t ncaps, const double* X, std::size_t N,
                       std::size_t L, double margin, std::uint8_t* out, int threads = 1, double* clear = nullptr);

// Swept: the convex hull of each capsule at the pose pair (XA[i], XB[i]) (Tesseract's cast model) proven free.
void field_check_swept(const PartField& f, const Capsule* caps, std::size_t ncaps, const double* XA,
                       const double* XB, std::size_t N, std::size_t L, double margin, std::uint8_t* out,
                       int threads = 1);

}  // namespace lithocam
