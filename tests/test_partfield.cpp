// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Property tests of the part distance field (include/lithocam/partfield.hpp):
//   P1 soundness      lower_bound(x) <= exact distance to the union of the pieces (oriented boxes), random x
//   P2 tightness      lower_bound(x) >= exact - (3.233 cell + eps) inside the grid (boxes with their face normals)
//   P3 EDT            node values equal brute-force distance to the marked nodes (rounded down, float)
//   P4 capsule        a proven capsule has sampled clearance >= r + margin everywhere along it
//   P5 swept          a proven swept capsule: the hull of its axis at the two poses has clearance >= r + margin
//   P6 threads        field_check_poses / _swept give the same flags for 1, 3 and all threads
//   P7 axes only      pieces without face lists (axis directions only) still give sound bounds
//   P8 certificates   a proven pose's clearance (min over capsules of distance - r) holds at sampled points
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "check.hpp"
#include "lithocam/partfield.hpp"

using namespace lithocam;

namespace {

struct Box {
    double c[3];
    double R[9];   // columns = box axes (row-major storage R[3 * row + col])
    double h[3];
};

double box_dist(const Box& b, const double* p) {
    const double d[3] = {p[0] - b.c[0], p[1] - b.c[1], p[2] - b.c[2]};
    double s = 0;
    for (int a = 0; a < 3; ++a) {
        const double u = d[0] * b.R[a] + d[1] * b.R[3 + a] + d[2] * b.R[6 + a];   // coordinate along axis a
        const double e = std::max(0.0, std::abs(u) - b.h[a]);
        s += e * e;
    }
    return std::sqrt(s);
}

void rot(lcheck::Gen& g, double* R) {
    // random rotation from a random unit quaternion
    double q[4];
    double n = 0;
    do {
        for (double& v : q) v = g.uniform(-1, 1);
        n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    } while (n < 1e-3 || n > 1);
    for (double& v : q) v /= n;
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double M[9] = {1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                         2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                         2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)};
    std::copy(M, M + 9, R);
}

struct Scene {
    std::vector<Box> boxes;
    std::vector<double> verts;
    std::vector<std::int64_t> voff{0};
    std::vector<std::int32_t> faces;
    std::vector<std::int64_t> foff{0};
    double dist(const double* p) const {
        double d = 1e300;
        for (const Box& b : boxes) d = std::min(d, box_dist(b, p));
        return d;
    }
};

Scene make_scene(lcheck::Gen& g, int nboxes, bool with_faces, double span) {
    Scene s;
    for (int k = 0; k < nboxes; ++k) {
        Box b;
        for (int a = 0; a < 3; ++a) b.c[a] = g.uniform(0, span), b.h[a] = g.uniform(0.5, span / 6);
        if (g.integer(0, 3) == 0) {
            const double I[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
            std::copy(I, I + 9, b.R);
        } else {
            rot(g, b.R);
        }
        s.boxes.push_back(b);
        for (int m = 0; m < 8; ++m) {
            const double sx = (m & 1) ? 1 : -1, sy = (m & 2) ? 1 : -1, sz = (m & 4) ? 1 : -1;
            for (int r = 0; r < 3; ++r)
                s.verts.push_back(b.c[r] + b.R[3 * r] * sx * b.h[0] + b.R[3 * r + 1] * sy * b.h[1] +
                                  b.R[3 * r + 2] * sz * b.h[2]);
        }
        s.voff.push_back(s.voff.back() + 8);
        if (with_faces) {
            // the six faces as quads (orientation does not matter: both signs are used)
            const int F[6][4] = {{0, 2, 6, 4}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 5, 7, 6}};
            for (const auto& f : F) {
                s.faces.push_back(4);
                for (int v : f) s.faces.push_back(v);
            }
        }
        s.foff.push_back(static_cast<std::int64_t>(s.faces.size()));
    }
    return s;
}

PartField build(const Scene& s, double cell, int threads = 0) {
    FieldParams p;
    p.cell = cell;
    p.pad = 6 * cell;
    p.eps = 1e-6;
    return build_part_field(s.verts.data(), s.voff.data(), s.faces.empty() ? nullptr : s.faces.data(),
                            s.foff.data(), s.boxes.size(), p, threads);
}

double seg_min_dist(const Scene& s, const double* a, const double* b, int n) {
    double m = 1e300;
    for (int i = 0; i <= n; ++i) {
        const double t = double(i) / n;
        const double x[3] = {a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t};
        m = std::min(m, s.dist(x));
    }
    return m;
}

}  // namespace

int main() {
    lcheck::Gen g(20261116);
    long cases = 0;
    long proven_caps = 0, proven_swept = 0, inside_points = 0, control_hits = 0, mask_diff = 0;
    for (int scene = 0; scene < 24; ++scene) {
        const bool faces = scene % 4 != 3;                  // P7: every fourth scene has axes only
        const double span = g.uniform(20, 120), cell = g.uniform(0.6, 3.0);
        Scene s = make_scene(g, g.integer(1, 12), faces, span);
        PartField f = build(s, cell);
        const double eb = f.error_bound();
        // P1, P2
        for (int i = 0; i < 20000; ++i, ++cases) {
            double p[3];
            for (double& v : p) v = g.uniform(-0.4 * span, 1.4 * span);
            const double d = s.dist(p), lb = f.lower_bound(p);
            // negative control: without the voxel term (cell sqrt(3)/2) the bound would be wrong somewhere
            if (lb > 0 && d < lb + 0.5 * std::sqrt(3.0) * f.cell) ++control_hits;
            lcheck::expect(lb <= d + 1e-9, "P1 lower_bound <= distance",
                           "scene " + std::to_string(scene) + " lb " + std::to_string(lb) + " d " + std::to_string(d));
            bool in_grid = true;
            for (int a = 0; a < 3; ++a) {
                const double u = (p[a] - f.origin[a]) / f.cell;
                in_grid = in_grid && u >= 0 && u <= f.n[a] - 1;
            }
            if (faces && in_grid && d > 0) {
                ++inside_points;
                // a node near a box corner is marked up to sqrt(3) * cell sqrt(3)/2 = 1.5 cell out; plus the
                // voxel and interpolation terms (sqrt(3) cell): 3.232 cell
                lcheck::expect(lb >= d - 3.233 * f.cell - f.eps - 1e-9, "P2 lower_bound tight",
                               "lb " + std::to_string(lb) + " d " + std::to_string(d) + " cell " + std::to_string(f.cell));
            }
        }
        lcheck::expect(eb >= std::sqrt(3.0) * f.cell, "error_bound >= cell sqrt 3");
        // P3 on small grids
        const std::size_t ntot = f.dist.size();
        if (ntot <= 60000) {
            std::vector<std::array<int, 3>> marked;
            for (int k = 0; k < f.n[2]; ++k)
                for (int j = 0; j < f.n[1]; ++j)
                    for (int i = 0; i < f.n[0]; ++i)
                        if (f.dist[(static_cast<std::size_t>(k) * f.n[1] + j) * f.n[0] + i] == 0.0f)
                            marked.push_back({i, j, k});
            for (int t = 0; t < 3000; ++t, ++cases) {
                const int i = g.integer(0, f.n[0] - 1), j = g.integer(0, f.n[1] - 1), k = g.integer(0, f.n[2] - 1);
                double best = 1e300;
                for (const auto& m : marked) {
                    const double dx = m[0] - i, dy = m[1] - j, dz = m[2] - k;
                    best = std::min(best, dx * dx + dy * dy + dz * dz);
                }
                const double exact = std::sqrt(best) * f.cell;
                const double got = f.dist[(static_cast<std::size_t>(k) * f.n[1] + j) * f.n[0] + i];
                lcheck::expect(got <= exact && got >= exact * (1 - 1e-6) - 1e-6, "P3 EDT exact, rounded down",
                               "got " + std::to_string(got) + " exact " + std::to_string(exact));
            }
        }
        // P4 capsules
        for (int c = 0; c < 400; ++c, ++cases) {
            double a[3], b[3];
            for (int q = 0; q < 3; ++q) a[q] = g.uniform(-0.3 * span, 1.3 * span), b[q] = a[q] + g.uniform(-span, span);
            const double r = g.uniform(0, span / 8), margin = g.uniform(0.01, 2.0);
            if (capsule_free(f, a, b, r, margin)) {
                ++proven_caps;
                const double md = seg_min_dist(s, a, b, 4000);
                lcheck::expect(md >= r + margin - 1e-9, "P4 proven capsule is clear",
                               "sampled " + std::to_string(md) + " need " + std::to_string(r + margin));
            }
        }
        // P5, P6 swept and threads, with link transforms
        const std::size_t N = 300, L = 2;
        std::vector<double> XA(N * L * 12), XB(N * L * 12);
        auto rand_tf = [&](double* T, const double* base, double jitter) {
            double R[9];
            rot(g, R);
            for (int r_ = 0; r_ < 3; ++r_) {
                for (int c_ = 0; c_ < 3; ++c_) T[4 * r_ + c_] = R[3 * r_ + c_];
                T[4 * r_ + 3] = (base ? base[4 * r_ + 3] : g.uniform(-0.2 * span, 1.2 * span)) + g.uniform(-jitter, jitter);
            }
        };
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t l = 0; l < L; ++l) {
                rand_tf(&XA[(i * L + l) * 12], nullptr, 0);
                rand_tf(&XB[(i * L + l) * 12], &XA[(i * L + l) * 12], span / 10);
            }
        std::vector<Capsule> caps(3);
        for (std::size_t c = 0; c < caps.size(); ++c) {
            caps[c].link = static_cast<int>(c % L);
            for (int q = 0; q < 3; ++q) caps[c].a[q] = g.uniform(-span / 10, span / 10), caps[c].b[q] = g.uniform(-span / 4, span / 4);
            caps[c].r = g.uniform(0, span / 20);
        }
        const double margin = 0.5;
        std::vector<std::uint8_t> o1(N), o3(N), oa(N), s1(N), s3(N);
        field_check_poses(f, caps.data(), caps.size(), XA.data(), N, L, margin, o1.data(), 1);
        field_check_poses(f, caps.data(), caps.size(), XA.data(), N, L, margin, o3.data(), 3);
        field_check_poses(f, caps.data(), caps.size(), XA.data(), N, L, margin, oa.data(), 0);
        field_check_swept(f, caps.data(), caps.size(), XA.data(), XB.data(), N, L, margin, s1.data(), 1);
        field_check_swept(f, caps.data(), caps.size(), XA.data(), XB.data(), N, L, margin, s3.data(), 3);
        lcheck::expect(o1 == o3 && o1 == oa, "P6 poses equal for 1, 3, all threads");
        // P8 clearance certificates: same mask; every capsule point keeps distance - r >= the certificate
        std::vector<std::uint8_t> oc(N);
        std::vector<double> clr(N);
        field_check_poses(f, caps.data(), caps.size(), XA.data(), N, L, margin, oc.data(), 2, clr.data());
        // the clearance walk takes half steps, so it visits other points: the masks may differ near the bound
        // (both are sound); count the differences
        for (std::size_t i = 0; i < N; ++i) mask_diff += oc[i] != o1[i];
        for (std::size_t i = 0; i < N; ++i) {
            if (!oc[i]) continue;
            lcheck::expect(clr[i] >= margin - 1e-9, "P8 certificate >= margin");
            for (const Capsule& C : caps) {
                double A[3], B[3];
                const double* T = &XA[(i * L + C.link) * 12];
                for (int r_ = 0; r_ < 3; ++r_) {
                    A[r_] = T[4 * r_] * C.a[0] + T[4 * r_ + 1] * C.a[1] + T[4 * r_ + 2] * C.a[2] + T[4 * r_ + 3];
                    B[r_] = T[4 * r_] * C.b[0] + T[4 * r_ + 1] * C.b[1] + T[4 * r_ + 2] * C.b[2] + T[4 * r_ + 3];
                }
                const double md = seg_min_dist(s, A, B, 3000);
                ++cases;
                lcheck::expect(md - C.r >= clr[i] - 1e-9, "P8 certified clearance holds",
                               "sampled " + std::to_string(md - C.r) + " cert " + std::to_string(clr[i]));
            }
        }
        lcheck::expect(s1 == s3, "P6 swept equal for 1, 3 threads");
        auto tf = [](const double* T, const double* p, double* o) {
            for (int r_ = 0; r_ < 3; ++r_) o[r_] = T[4 * r_] * p[0] + T[4 * r_ + 1] * p[1] + T[4 * r_ + 2] * p[2] + T[4 * r_ + 3];
        };
        for (std::size_t i = 0; i < N; ++i, ++cases) {
            if (o1[i]) {   // every capsule clear at pose A
                for (const Capsule& C : caps) {
                    double A[3], B[3];
                    tf(&XA[(i * L + C.link) * 12], C.a, A);
                    tf(&XA[(i * L + C.link) * 12], C.b, B);
                    const double md = seg_min_dist(s, A, B, 3000);
                    lcheck::expect(md >= C.r + margin - 1e-9, "P6 proven pose capsule is clear");
                }
            }
            if (s1[i]) {
                ++proven_swept;
                for (const Capsule& C : caps) {
                    double A0[3], A1[3], B0[3], B1[3];
                    tf(&XA[(i * L + C.link) * 12], C.a, A0);
                    tf(&XA[(i * L + C.link) * 12], C.b, A1);
                    tf(&XB[(i * L + C.link) * 12], C.a, B0);
                    tf(&XB[(i * L + C.link) * 12], C.b, B1);
                    // random points of conv(A0, A1, B0, B1) and its corners and edges
                    double worst = 1e300;
                    for (int t = 0; t < 4000; ++t) {
                        double w[4];
                        double sum = 0;
                        for (double& v : w) v = -std::log(g.uniform(1e-12, 1.0)), sum += v;
                        if (t < 4) {
                            for (int q = 0; q < 4; ++q) w[q] = q == t ? 1.0 : 0.0;
                            sum = 1;
                        }
                        double x[3];
                        for (int q = 0; q < 3; ++q)
                            x[q] = (w[0] * A0[q] + w[1] * A1[q] + w[2] * B0[q] + w[3] * B1[q]) / sum;
                        worst = std::min(worst, s.dist(x));
                    }
                    lcheck::expect(worst >= C.r + margin - 1e-9, "P5 proven swept hull is clear",
                                   "worst " + std::to_string(worst) + " need " + std::to_string(C.r + margin));
                }
            }
        }
    }
    std::printf("proven capsules %ld, proven swept poses %ld, P2 points %ld, control: %ld points closer than the "
                "bound without its voxel term\n", proven_caps, proven_swept, inside_points, control_hits);
    lcheck::expect(control_hits > 0, "negative control: the voxel term is needed (test has teeth)");
    std::printf("P8: %ld of %d poses differ between the plain and the clearance walk\n", mask_diff, 24 * 300);
    lcheck::expect(proven_caps > 500, "P4 has proven cases to check");
    lcheck::expect(proven_swept > 50, "P5 has proven cases to check");
    return lcheck::finish("partfield", cases);
}
