// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
// Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
// Source: native/discontinuity_worker/frahan_discontinuity_worker.cpp (clean-room), as a library without file I/O,
// with the 180 degree dip-direction fix.
//
// Joint and vein sets from a point cloud: CSR-grid kNN, PCA normals with surface variation (Pauly et al. 2002),
// FACETS-style planar region growing (Dewez et al. 2016), Watson axial mean shift of the facet poles (after the DSE
// set step of Riquelme et al. 2014), ISRM set spacing. python/src/lithocam/stoneplan/joints.py is the same algorithm.
//
// Frame: x east, y north, z up. Dip direction = azimuth (clockwise from north) of the steepest DOWNWARD line of the
// plane = atan2(-px, -py) of the lower-hemisphere pole p. Frahan v0.1.0-0.1.2 returned atan2(px, py), the pole trend,
// 180 deg off.
#pragma once

#include <vector>

namespace lithocam {

struct P3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

/// Unit normal folded to the lower hemisphere (z <= 0); vertical planes broken by x, then y.
P3 lower_hemisphere(P3 n);

/// Dip [0, 90] and dip direction [0, 360) in degrees of the plane with normal n (either sign).
void dip_dipdir(P3 n, double& dip_deg, double& dipdir_deg);

/// Lower-hemisphere pole of the plane with this dip and dip direction (inverse of dip_dipdir).
P3 pole_from_dip_dipdir(double dip_deg, double dipdir_deg);

struct JointOptions {
    int k = 24;                       // neighbours for normals and connectivity
    double angle_deg = 12.0;          // region growing: axial normal agreement
    double band_factor = 2.5;         // region growing: plane band = factor * point spacing
    double seed_eta = 0.06;           // seeds only from points with surface variation below this
    int min_facet = 40;               // points
    double bandwidth_deg = 15.0;      // mean-shift kernel width
    double merge_deg = 8.0;           // converged modes closer than this are one set
    int min_set = 4;                  // facets
    double min_share = 0.02;          // share of facet points
};

struct Facet {
    P3 pole, centroid;
    double dip = 0.0, dipdir = 0.0;
    std::vector<int> points;          // indices into the input cloud
};

struct JointSet {
    P3 pole;
    double dip = 0.0, dipdir = 0.0;
    int facets = 0;
    double point_share = 0.0;
    double spacing = 0.0;             // ISRM set spacing, cloud units
};

struct JointResult {
    double point_spacing = 0.0;       // median nearest-neighbour distance (sampled)
    std::vector<P3> normals;          // per point, lower hemisphere
    std::vector<double> eta;          // per point surface variation l0 / (l0 + l1 + l2)
    std::vector<Facet> facets;
    std::vector<int> facet_set;       // per facet: index into sets, or -1
    std::vector<JointSet> sets;       // largest point share first
};

/// Normals, facets and joint sets of a point cloud. Throws std::invalid_argument for fewer than k + 1 points.
JointResult joint_sets(const std::vector<P3>& cloud, const JointOptions& opt = {});

/// k nearest neighbours of every point (excluding the point) on a counting-sort CSR grid; `knn` is n * k, -1 padded.
void knn_grid(const std::vector<P3>& cloud, int k, std::vector<int>& knn, double& median_spacing);

}  // namespace lithocam
