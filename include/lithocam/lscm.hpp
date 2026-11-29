// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Least squares conformal map (LSCM) of a triangle mesh to the plane, with lithocam's own sparse matrix and
// conjugate-gradient solver (no external library).
//
// Method: Levy, Petitjean, Ray and Maillot 2002, "Least squares conformal maps for automatic texture atlas
// generation", ACM Transactions on Graphics 21(3), doi 10.1145/566654.566590. Each triangle is laid out in its own
// orthonormal frame (x_k, y_k); with W_k = (x_{k+2} - x_{k+1}) + i (y_{k+2} - y_{k+1}) (indices mod 3) and the
// complex unknown U = u + i v per vertex, the conformal energy of the triangle is |sum_k W_k U_k|^2 / (2 A). The sum
// over the triangles is a least-squares problem in the real unknowns (u, v); two pinned vertices remove the
// similarity freedom (translation, rotation, scale) and leave a unique minimiser on a connected mesh (a free
// boundary: the boundary takes whatever shape minimises the energy).
//
// Solver: conjugate gradients on the normal equations A^T A x = A^T b (CGNR), Jacobi preconditioned, A in
// compressed sparse rows. The start is the planar projection of the mesh on its best-fit plane, moved by the
// similarity that puts the two pinned vertices at their pinned positions, so a near-flat surface converges in a few
// iterations.
//
// Pins: two vertices far apart (a double sweep for the farthest pair, on the boundary when there is one), at
// (0, 0) and (d, 0), d their 3D distance. normalise = true then moves and scales the result so that the total
// map area equals the total 3D area and the uv centroid of the area is at the origin.
//
// Distortion per triangle, from the singular values s1 >= s2 of the map's Jacobian (3D triangle frame to uv):
// angle distortion s1 / s2 (1 = conformal), area ratio s1 s2 = uv area / 3D area.
//
// Meshes are flat arrays: vertices (x0, y0, z0, x1, ...) and triangles (a0, b0, c0, a1, ...), 0-based indices.
// Bad input (sizes, indices out of range, fewer than 3 vertices, no triangle, a disconnected mesh, equal pins)
// raises std::invalid_argument. Triangles of zero area are left out of the energy (their vertices still map).
#pragma once

#include <cstddef>
#include <vector>

namespace lithocam {

// Compressed sparse rows. Built from (row, column, value) triplets; duplicates are summed.
struct SparseMatrix {
    int rows = 0;
    int cols = 0;
    std::vector<int> row_start;   // rows + 1 entries
    std::vector<int> col;
    std::vector<double> val;
};

SparseMatrix sparse_from_triplets(int rows, int cols, const std::vector<int>& r, const std::vector<int>& c,
                                  const std::vector<double>& v);
std::vector<double> sparse_multiply(const SparseMatrix& a, const std::vector<double>& x);             // A x
std::vector<double> sparse_multiply_transpose(const SparseMatrix& a, const std::vector<double>& y);   // A^T y

struct CgResult {
    std::vector<double> x;
    int iterations = 0;
    double residual = 0.0;   // ||A^T (b - A x)|| / ||A^T b|| at the end
    bool converged = false;
};

// Least squares min ||A x - b|| by conjugate gradients on the normal equations, Jacobi preconditioned.
// x0 empty = start at zero. max_iter 0 = 4 * cols + 100.
CgResult least_squares_cg(const SparseMatrix& a, const std::vector<double>& b, const std::vector<double>& x0,
                          double tol, int max_iter);

struct LscmResult {
    std::vector<double> uv;   // (u0, v0, u1, v1, ...) per vertex
    int pin_a = -1;
    int pin_b = -1;
    int iterations = 0;
    double residual = 0.0;
    bool converged = false;
    double energy = 0.0;      // conformal energy sum |sum W U|^2 / (2A) of the result, before normalising
};

struct LscmDistortion {
    std::vector<double> angle;   // s1 / s2 per triangle (1 = conformal); 1 for a degenerate triangle
    std::vector<double> area;    // uv area / 3D area per triangle; 0 for a degenerate triangle
    double angle_mean = 1.0;     // area-weighted mean of the angle distortion
    double angle_max = 1.0;
    double area_min = 0.0;       // of the area ratio over the non-degenerate triangles
    double area_max = 0.0;
    double flipped = 0.0;        // number of triangles whose uv orientation is reversed
};

// Two vertices far apart (double sweep), taken on the mesh boundary when it has one.
std::vector<int> lscm_far_pins(const std::vector<double>& vertices, const std::vector<int>& triangles);

// LSCM of a connected triangle mesh. pin_a / pin_b < 0: chosen by lscm_far_pins. tol: relative residual of the
// normal equations. max_iter 0: the solver default.
LscmResult lscm(const std::vector<double>& vertices, const std::vector<int>& triangles, int pin_a, int pin_b,
                bool normalise, double tol, int max_iter);

// Per-triangle angle and area distortion of a map uv of the mesh.
LscmDistortion lscm_distortion(const std::vector<double>& vertices, const std::vector<int>& triangles,
                               const std::vector<double>& uv);

}  // namespace lithocam
