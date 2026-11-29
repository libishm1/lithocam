// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
// Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
//
// Scan registration and surface comparison, property tests with seeded random cases. Tolerances are relative to
// the size of the data (mm, m and quarry scales are all exercised):
//   GridNN nearest and k-nearest equal brute force, including queries far outside the cloud;
//   point-to-plane and point-to-point ICP recover random rigid motions;
//   outliers in the target do not steer the pre-alignment, far-apart clouds are still rescued (Frahan KB-14);
//   offset spheres give the offset both ways, a bump shows in the Hausdorff distance and not in the mean;
//   PCA normals are perpendicular to planes and oriented consistently on a sphere;
//   Kabsch recovers the motion of 3+ pairs, collinear pairs are refused;
//   coarse alignment plus ICP recovers arbitrary rotations of an asymmetric part;
//   percentiles equal the sorted-order definition.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "lithocam/registration.hpp"

using namespace lithocam;

namespace {

constexpr double kPi = 3.14159265358979323846;

std::vector<double> terrain(int n, double step, double amp, std::vector<double>* normals) {
    std::vector<double> P;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            double x = i * step, y = j * step, L = n * step;
            double z = amp * (std::sin(6.0 * x / L) * std::cos(4.0 * y / L) + 0.4 * std::sin(11.0 * (x + 0.3 * y) / L)) +
                       0.02 * x;
            P.insert(P.end(), {x, y, z});
            if (normals) {
                double gx = amp * (6.0 / L * std::cos(6.0 * x / L) * std::cos(4.0 * y / L) +
                                   0.4 * 11.0 / L * std::cos(11.0 * (x + 0.3 * y) / L)) + 0.02;
                double gy = amp * (-4.0 / L * std::sin(6.0 * x / L) * std::sin(4.0 * y / L) +
                                   0.4 * 3.3 / L * std::cos(11.0 * (x + 0.3 * y) / L));
                double m = std::sqrt(gx * gx + gy * gy + 1);
                normals->insert(normals->end(), {-gx / m, -gy / m, 1 / m});
            }
        }
    return P;
}

std::vector<double> sphere(double r, int n, lcheck::Gen& g, std::vector<double>* normals) {
    std::vector<double> P;
    for (int i = 0; i < n; ++i) {
        double z = g.uniform(-1, 1), a = g.uniform(0, 2 * kPi), s = std::sqrt(1 - z * z);
        double u[3] = {s * std::cos(a), s * std::sin(a), z};
        P.insert(P.end(), {r * u[0], r * u[1], r * u[2]});
        if (normals) normals->insert(normals->end(), {u[0], u[1], u[2]});
    }
    return P;
}

Mat4 random_motion(lcheck::Gen& g, double max_deg, double max_t) {
    double ax[3] = {g.uniform(-1, 1), g.uniform(-1, 1), g.uniform(-1, 1)};
    double L = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
    double ang = g.uniform(0.2, max_deg) * kPi / 180;
    return rigid_from_rotvec(ax[0] / L * ang, ax[1] / L * ang, ax[2] / L * ang, g.uniform(-max_t, max_t),
                             g.uniform(-max_t, max_t), g.uniform(-max_t, max_t));
}

// Largest displacement of the points under a * b compared with no motion (motion error over a part).
double motion_error(const Mat4& a, const Mat4& b, const std::vector<double>& pts) {
    Mat4 c = compose(a, b);
    std::vector<double> q = transform_points(c, pts);
    double worst = 0;
    for (std::size_t i = 0; i < pts.size(); i += 3)
        worst = std::max(worst, std::hypot(q[i] - pts[i], q[i + 1] - pts[i + 1], q[i + 2] - pts[i + 2]));
    return worst;
}

std::vector<double> every(const std::vector<double>& P, int k) {
    std::vector<double> out;
    for (std::size_t i = 0; i < P.size() / 3; i += static_cast<std::size_t>(k))
        out.insert(out.end(), P.begin() + static_cast<std::ptrdiff_t>(3 * i), P.begin() + static_cast<std::ptrdiff_t>(3 * i + 3));
    return out;
}

}  // namespace

int main() {
    long cases = 0;
    lcheck::Gen g(20261114);
    auto t0 = std::chrono::steady_clock::now();
    auto lap = [&t0] {
        auto t1 = std::chrono::steady_clock::now();
        double s = std::chrono::duration<double>(t1 - t0).count();
        t0 = t1;
        std::printf("  (%.1f s)\n", s);
    };

    // 1) GridNN nearest equals brute force (uniform boxes, thin sheets, clusters; near and far queries; 3 scales)
    {
        double worst = 0;
        for (int t = 0; t < 36; ++t) {
            double s = std::vector<double>{0.05, 1.0, 25.0}[t % 3];
            int kind = (t / 3) % 3, n = g.integer(50, 4000);
            std::vector<double> P;
            for (int i = 0; i < n; ++i) {
                if (kind == 0) P.insert(P.end(), {g.uniform(0, 10 * s), g.uniform(0, 10 * s), g.uniform(0, 10 * s)});
                if (kind == 1) P.insert(P.end(), {g.uniform(0, 10 * s), g.uniform(0, 10 * s), g.uniform(0, 0.01 * s)});
                if (kind == 2) {
                    double c = (i % 4) * 3.0 * s;
                    P.insert(P.end(), {c + g.uniform(0, 0.2 * s), c + g.uniform(0, 0.2 * s), g.uniform(0, 0.2 * s)});
                }
            }
            double cell = t % 2 ? 0.0 : g.uniform(0.05, 2.0) * s;     // auto and given cells
            GridNN grid(P, cell);
            std::vector<double> Q;
            for (int i = 0; i < 300; ++i) {
                double f = i < 250 ? 12.0 : 4000.0;                    // some queries thousands of sizes away
                Q.insert(Q.end(), {g.uniform(-f, f) * s, g.uniform(-f, f) * s, g.uniform(-f, f) * s});
            }
            NNResult a = nearest_all(grid, Q), b = brute_force_nearest(P, Q);
            for (std::size_t i = 0; i < a.index.size(); ++i) {
                std::size_t j = static_cast<std::size_t>(a.index[i]);
                double dj = std::hypot(P[3 * j] - Q[3 * i], P[3 * j + 1] - Q[3 * i + 1], P[3 * j + 2] - Q[3 * i + 2]);
                double err = std::max(std::fabs(a.distance[i] - b.distance[i]), std::fabs(dj - b.distance[i]));
                worst = std::max(worst, err / s);
                lcheck::expect(err <= 1e-12 * s * std::max(1.0, b.distance[i] / s), "GridNN nearest equals brute force",
                               "case " + std::to_string(t) + " query " + std::to_string(i));
            }
            // k nearest: the sorted distances equal brute force
            for (int i = 0; i < 40; ++i) {
                int k = g.integer(1, 24);
                const double* q = &Q[3 * static_cast<std::size_t>(i)];
                std::vector<int> got = grid.knn(q[0], q[1], q[2], k);
                std::vector<double> all;
                for (std::size_t j = 0; j < P.size(); j += 3)
                    all.push_back(std::hypot(P[j] - q[0], P[j + 1] - q[1], P[j + 2] - q[2]));
                std::sort(all.begin(), all.end());
                bool ok = got.size() == std::min<std::size_t>(static_cast<std::size_t>(k), all.size());
                for (std::size_t m = 0; ok && m < got.size(); ++m) {
                    std::size_t j = static_cast<std::size_t>(got[m]);
                    double d = std::hypot(P[3 * j] - q[0], P[3 * j + 1] - q[1], P[3 * j + 2] - q[2]);
                    ok = std::fabs(d - all[m]) <= 1e-12 * s * std::max(1.0, all[m] / s);
                }
                lcheck::expect(ok, "GridNN k nearest equal brute force", "case " + std::to_string(t));
            }
            ++cases;
        }
        std::printf("GridNN: 36 clouds x 300 queries (50 far outside) + 40 kNN each, worst |grid - brute| / size %.2e\n",
                    worst);
        lap();
    }

    // 2) ICP recovers random rigid motions (point to plane and point to point, three scales)
    for (int plane = 1; plane >= 0; --plane) {
        double worst = 0;
        int iters = 0;
        for (int t = 0; t < 24; ++t) {
            double s = std::vector<double>{0.05, 1.0, 25.0}[t % 3];
            std::vector<double> nB;
            std::vector<double> B = terrain(70, 1.0 * s, 8.0 * s, &nB);
            GridNN grid(B, 0.0);
            // point to plane: a few degrees and a few sample spacings. Point to point locks onto the sample grid
            // (minima one spacing apart) from such starts, so it is held to its basin: displacements under half a
            // spacing (0.15 deg over 70 spacings, 0.15 spacing).
            Mat4 M = plane ? random_motion(g, 4.0, 2.0 * s) : random_motion(g, 0.15, 0.15 * s);
            std::vector<double> A = transform_points(M, every(B, 3));
            IcpParams p;
            p.point_to_plane = plane == 1;
            IcpResult r = icp(A, grid, nB, identity4(), p);
            double err = motion_error(r.transform, M, every(B, 3)) / s;     // in sample spacings
            worst = std::max(worst, err);
            iters += r.iterations;
            lcheck::expect(err < 1e-4, plane ? "point-to-plane ICP recovers the motion"
                                             : "point-to-point ICP recovers the motion in its basin",
                           "case " + std::to_string(t) + " error " + std::to_string(err) + " spacings");
            lcheck::expect(r.rms_after < r.rms_before, "ICP lowers the RMS");
            if (!plane) {                                      // outside the basin: never worse than the start
                Mat4 F = random_motion(g, 4.0, 2.0 * s);
                IcpResult rf = icp(transform_points(F, every(B, 3)), grid, nB, identity4(), p);
                lcheck::expect(rf.rms_after <= rf.rms_before, "point-to-point ICP never raises the RMS");
            }
            ++cases;
        }
        std::printf("ICP %s: 24 motions %s on a 70 x 70 terrain, worst motion error %.2e spacings, mean %.1f "
                    "iterations\n", plane ? "point to plane" : "point to point",
                    plane ? "up to 4 deg / 2 spacings" : "inside half a spacing", worst, iters / 24.0);
        lap();
    }

    // 3) Frahan KB-14: outliers in the target must not steer the pre-alignment; far-apart clouds are rescued
    {
        int bad = 0;
        for (int t = 0; t < 60; ++t) {
            double s = std::vector<double>{0.05, 1.0, 25.0}[t % 3];
            std::vector<double> src;
            for (int x = 0; x < 4; ++x)
                for (int y = 0; y < 4; ++y)
                    for (int z = 0; z < 4; ++z) src.insert(src.end(), {x * s, y * s, z * s});
            std::vector<double> tgt = src;
            int nout = g.integer(1, 3);
            for (int k = 0; k < nout; ++k) {
                double mag = s * g.uniform(100, 5100);
                tgt.insert(tgt.end(), {(g.uniform(0, 1) < 0.5 ? -1 : 1) * mag, (g.uniform(0, 1) < 0.5 ? -1 : 1) * mag,
                                       (g.uniform(0, 1) < 0.5 ? -1 : 1) * mag});
            }
            GridNN grid(tgt, 0.0);
            IcpParams p;
            p.point_to_plane = false;
            p.multiscale = false;
            p.max_iterations = 10;
            p.trim_fraction = 0.1;
            IcpResult r = icp(src, grid, {}, identity4(), p);
            if (!(r.rms_after < 1e-3 * std::max(1.0, s))) ++bad;
            ++cases;
        }
        lcheck::expect(bad == 0, "outliers in the target do not steer the registration (KB-14)",
                       std::to_string(bad) + " of 60");
        std::vector<double> src, tgt;
        for (int x = 0; x < 4; ++x)
            for (int y = 0; y < 4; ++y)
                for (int z = 0; z < 4; ++z) {
                    src.insert(src.end(), {double(x), double(y), double(z)});
                    tgt.insert(tgt.end(), {x + 400.0, y + 250.0, z - 180.0});
                }
        tgt.insert(tgt.end(), {90000, -70000, 40000, -50000, 60000, -30000});
        IcpParams p;
        p.point_to_plane = false;
        p.multiscale = false;
        p.max_iterations = 20;
        IcpResult r = icp(src, GridNN(tgt, 0.0), {}, identity4(), p);
        lcheck::expect(r.rms_after < 1e-3, "far-apart, outlier-contaminated clouds are pre-aligned and converge");
        lcheck::expect(r.diagnostics.find("pre-alignment") != std::string::npos, "the pre-alignment is reported");
        ++cases;
        std::printf("KB-14: 60 outlier-contaminated targets, %d failed; far apart + outliers RMS %.2e\n", bad,
                    r.rms_after);
        lap();
    }

    // 4) offset spheres give the offset both ways (point to plane removes the sampling error)
    {
        for (int t = 0; t < 6; ++t) {
            double R = std::vector<double>{5.0, 50.0, 500.0}[t % 3], d = R * g.uniform(0.002, 0.02);
            std::vector<double> nA, nB;
            std::vector<double> A = sphere(R + d, 30000, g, &nA), B = sphere(R, 30000, g, &nB);
            HausdorffResult h = hausdorff(A, nA, B, nB);
            lcheck::expect(std::fabs(h.a_to_b.mean - d) < 0.05 * d + 1e-3 * R, "offset sphere: mean A->B = offset",
                           std::to_string(h.a_to_b.mean) + " vs " + std::to_string(d));
            lcheck::expect(std::fabs(h.b_to_a.mean - d) < 0.05 * d + 1e-3 * R, "offset sphere: mean B->A = offset");
            lcheck::expect(h.a_to_b.max_below < 1e-9 && h.a_to_b.max_above > 0.9 * d, "offset sphere: A is above B");
            lcheck::expect(h.b_to_a.max_below < 1e-9, "offset sphere: B->A signed as A above B");
            lcheck::expect(std::fabs(h.hausdorff - d) < 0.25 * d + 2e-3 * R, "offset sphere: Hausdorff = offset");
            ++cases;
        }
        // a bump of stone left: the Hausdorff distance sees it, the mean does not
        std::vector<double> A, B, nA, nB;
        for (int j = 0; j < 200; ++j)
            for (int i = 0; i < 200; ++i) {
                double x = i * 0.5, y = j * 0.5, r2 = (x - 50) * (x - 50) + (y - 50) * (y - 50);
                double z = 3.0 * std::exp(-r2 / 4.0);
                double gx = z * (-2 * (x - 50) / 4.0), gy = z * (-2 * (y - 50) / 4.0), m = std::sqrt(gx * gx + gy * gy + 1);
                A.insert(A.end(), {x, y, z});
                nA.insert(nA.end(), {-gx / m, -gy / m, 1 / m});
                B.insert(B.end(), {x, y, 0.0});
                nB.insert(nB.end(), {0.0, 0.0, 1.0});
            }
        HausdorffResult h = hausdorff(A, nA, B, nB);
        lcheck::expect(h.hausdorff > 2.5 && h.a_to_b.mean < 0.05, "a 3 mm bump shows in the Hausdorff distance");
        lcheck::expect(std::fabs(h.a_to_b.max_above - 3.0) < 1e-9 && h.a_to_b.max_below == 0.0,
                       "the bump is above, nothing below");
        ++cases;
        std::printf("Hausdorff: offset spheres at 3 scales; bump 3 mm: Hausdorff %.3f, mean %.4f, p99 %.3f\n",
                    h.hausdorff, h.a_to_b.mean, h.a_to_b.p99);
        lap();
    }

    // 5) normals: planes give +-z exactly; a sphere gets outward normals by propagation, inward toward its centre
    {
        std::vector<double> P;
        for (int i = 0; i < 2000; ++i) P.insert(P.end(), {g.uniform(0, 10), g.uniform(0, 10), 2.0});
        std::vector<double> N = estimate_normals(P, 12, {});
        bool ok = true;
        for (std::size_t i = 0; i < N.size(); i += 3) ok = ok && std::fabs(N[i + 2] - 1.0) < 1e-12;
        lcheck::expect(ok, "plane: normals are +z (root faces +z)");
        std::vector<double> nT;
        std::vector<double> S = sphere(20.0, 8000, g, &nT);
        N = estimate_normals(S, 16, {});
        double worst = 0;
        for (std::size_t i = 0; i < N.size(); i += 3)
            worst = std::max(worst, std::acos(std::min(1.0, N[i] * nT[i] + N[i + 1] * nT[i + 1] + N[i + 2] * nT[i + 2])));
        lcheck::expect(worst * 180 / kPi < 10.0, "sphere: propagated normals point outward",
                       std::to_string(worst * 180 / kPi) + " deg");
        N = estimate_normals(S, 16, {0.0, 0.0, 0.0});
        ok = true;
        for (std::size_t i = 0; i < N.size(); i += 3) ok = ok && N[i] * nT[i] + N[i + 1] * nT[i + 1] + N[i + 2] * nT[i + 2] < 0;
        lcheck::expect(ok, "sphere: normals face the viewpoint at the centre");
        cases += 3;
        std::printf("normals: plane exact, sphere outward within %.2f deg\n", worst * 180 / kPi);
        lap();
    }

    // 6) Kabsch from point pairs
    {
        double worst = 0;
        for (int t = 0; t < 200; ++t) {
            double s = std::vector<double>{0.05, 1.0, 25.0}[t % 3];
            int n = g.integer(3, 12);
            std::vector<double> F;
            for (int i = 0; i < 3 * n; ++i) F.push_back(g.uniform(-50, 50) * s);
            Mat4 M = random_motion(g, 180.0, 100 * s);
            std::vector<double> T = transform_points(M, F);
            Mat4 K = kabsch(F, T);
            double err = motion_error(inverse_rigid(M), K, F) / s;
            worst = std::max(worst, err);
            lcheck::expect(err < 1e-9, "Kabsch recovers the motion of exact pairs");
            ++cases;
        }
        bool threw = false;
        try {
            kabsch({0, 0, 0, 1, 1, 1, 2, 2, 2}, {0, 0, 0, 1, 1, 1, 2, 2, 2});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        lcheck::expect(threw, "collinear pairs are refused");
        threw = false;
        try {
            kabsch({0, 0, 0, 1, 0, 0}, {0, 0, 0, 1, 0, 0});
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        lcheck::expect(threw, "fewer than 3 pairs are refused");
        cases += 2;
        std::printf("Kabsch: 200 random motions (any rotation), worst error %.2e (relative)\n", worst);
        lap();
    }

    // 7) coarse alignment + ICP: arbitrary rotations of an asymmetric part
    {
        std::vector<double> B;
        for (int i = 0; i < 12000; ++i) {                     // ellipsoid 60 x 35 x 20 with an off-axis bump
            double z = g.uniform(-1, 1), a = g.uniform(0, 2 * kPi), s = std::sqrt(1 - z * z);
            double u[3] = {s * std::cos(a), s * std::sin(a), z};
            double bump = 1.0 + 0.35 * std::exp(-((u[0] - 0.6) * (u[0] - 0.6) + (u[1] - 0.5) * (u[1] - 0.5) +
                                                   (u[2] - 0.6) * (u[2] - 0.6)) / 0.08);
            B.insert(B.end(), {60 * u[0] * bump, 35 * u[1] * bump, 20 * u[2] * bump});
        }
        std::vector<double> nB = estimate_normals(B, 16, {});
        GridNN grid(B, 0.0);
        int bad = 0;
        double worst = 0;
        for (int t = 0; t < 12; ++t) {
            Mat4 M = random_motion(g, 180.0, 300.0);
            std::vector<double> A = transform_points(M, every(B, 2));
            CoarseResult c = coarse_align(A, grid, nB, 8, 3000);
            IcpParams p;
            IcpResult r = icp(A, grid, nB, c.transform, p);
            double err = motion_error(r.transform, M, every(B, 2));
            worst = std::max(worst, err);
            if (!(err < 0.05)) ++bad;
            ++cases;
        }
        lcheck::expect(bad == 0, "coarse alignment + ICP recovers arbitrary rotations", std::to_string(bad) + " of 12");
        std::printf("coarse + ICP: 12 arbitrary rotations of an asymmetric part (120 mm), worst error %.2e mm\n", worst);
        lap();
    }

    // 8) percentiles: numpy's linear interpolation between order statistics
    {
        for (int t = 0; t < 200; ++t) {
            int n = g.integer(1, 300);
            std::vector<double> u(static_cast<std::size_t>(n));
            for (double& v : u) v = g.uniform(0, 10);
            DeviationStats st = deviation_stats(u, u);
            std::sort(u.begin(), u.end());
            auto pct = [&](double p) {
                double pos = p / 100 * (n - 1);
                std::size_t lo = static_cast<std::size_t>(std::floor(pos));
                return lo + 1 < u.size() ? u[lo] + (pos - lo) * (u[lo + 1] - u[lo]) : u[lo];
            };
            lcheck::expect(std::fabs(st.p95 - pct(95)) < 1e-12 && std::fabs(st.p99 - pct(99)) < 1e-12 &&
                               st.max == u.back(),
                           "percentiles equal the sorted-order definition");
            ++cases;
        }
    }
    return lcheck::finish("registration", cases);
}
