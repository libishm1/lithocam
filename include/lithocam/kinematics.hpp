// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Closed-form inverse and forward kinematics of 6-axis arms over arrays of poses, and forward kinematics of a
// joint tree (every link frame) over arrays of joint vectors. A C++ transcription of
// python/src/lithocam/studio/analytic_ik.py (the same product-of-exponentials model, the same Paden-Kahan
// subproblems in the same order, the same branch codes, the same validity tests); that module stays the reference
// and builds the arm description (PoeArm) from the cell's URDF.
//
// Arm classes (see analytic_ik.py for the derivation and the references):
//   opw  ortho-parallel base, spherical wrist (Brandstoetter, Angerer and Hofbaur 2014): KUKA KR120 R2500, ABB IRB
//        6700, ... Branch code = 4 * shoulder + 2 * elbow + wrist.
//   ur   three parallel axes 2, 3, 4 (Hawkins 2013): UR10e. Branch code = 4 * shoulder + 2 * wrist + elbow.
// Subproblems (rows of the Lean review file PadenKahan.lean, theorems sp3_reduction, sp4_reduction,
// cos_sin_roots_solve, cos_sin_roots_complete):
//   sp4  n . rot(w, th) u = d               ->  A cos th + B sin th = C, A = up.n, B = (w x up).n, C = d - (n.w)(u.w)
//   sp3  |rot(w, th) u - v| = delta         ->  A = up.vp, B = (w x up).vp, C = (|up|^2 + |vp|^2 - (delta^2 - dz^2))/2
//   cos_sin: th = phi +- acos(C / R), R = hypot(A, B), phi = atan2(B, A); none when R <= SINGULAR or |C/R| > 1 + tol
//   sp1  rot(w, th) u = v across w          ->  th = atan2((up x vp).w, up.vp)
// Every returned branch is checked by forward kinematics (position and rotation within the tolerances), so a wrong
// branch never leaves the kernel valid.
#pragma once

#include <cstddef>
#include <cstdint>

namespace lithocam {

// The arm, in its root frame (metres): unit joint axes w and a point p on each, tool0 at zero M (row major 4 x 4)
// and its inverse, and the class points. Filled by analytic_ik.AnalyticIK (Python) from the URDF.
struct PoeArm {
    int kind = 0;                 // 0 opw, 1 ur
    double w[6][3] = {};
    double p[6][3] = {};
    double M[16] = {};
    double Minv[16] = {};
    double W[3] = {}, W_tool[3] = {}, a6[3] = {};                     // opw: wrist centre at zero, in tool0; across axis 6
    double P45[3] = {}, P56[3] = {}, P56_tool[3] = {}, a4[3] = {};    // ur: axis 4/5 and 5/6 points; across axis 4
    double verify_m = 1e-8;       // FK closure of a returned branch: position (m)
    double verify_rad = 1e-8;     // and rotation (Frobenius norm of the rotation difference)
    double acos_tol = 1e-9;       // an acos argument up to 1 + this is taken as 1
    double singular = 1e-7;       // projected length below which a subproblem has a free angle
};

// tool0 poses (n x 16, row major) of joint rows Q (n x 6). threads <= 0: one per logical CPU.
void poe_fk(const PoeArm& arm, const double* Q, std::size_t n, double* T, int threads);

// Every branch of the tool0 poses T (n x 16): Q (n x 8 x 6, each joint in [-pi, pi)) and valid (n x 8, 1 = solved and
// verified by FK). hint (n x 6, or nullptr = zeros): the joints that fix the free angle at a singularity. Rows that
// are not valid still hold the arithmetic's values (as the numpy reference does), or NaN.
void poe_ik(const PoeArm& arm, const double* T, std::size_t n, const double* hint, double* Q, std::uint8_t* valid,
            int threads);

// A joint tree for link frames: link i hangs from link parent[i] (< i, or -1 for the root, whose frame is `origin`)
// through origin[i] (3 x 4, row major) and a joint: type 0 fixed, 1 revolute (rotation about axis by q[qi]), 2
// prismatic (translation along axis by q[qi]); the joint motion is applied after the origin (URDF convention).
struct TreeLink {
    int parent = -1;
    int type = 0;
    int qi = -1;
    double origin[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    double axis[3] = {0, 0, 1};
};

// Frames of the links `out` (indices into links) for every joint row Q (n x dof), expressed in `frame` (3 x 4 row
// major, rigid; e.g. the part frame; nullptr = the root): X (n x nout x 12, row major 3 x 4) with rotation
// frame_R^T F_R and translation frame_R^T (F_t - frame_t) * scale, as lithocam.collfield computes it from Tesseract
// states. The layout is the one field_check_poses takes.
void tree_fk(const TreeLink* links, std::size_t nlinks, const double* Q, std::size_t n, std::size_t dof,
             const int* out, std::size_t nout, const double* frame, double scale, double* X, int threads);

}  // namespace lithocam
