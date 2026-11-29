// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Differential test of drop_cutter_batch, drop_cutter_grid and zigzag_threaded against their serial forms: random meshes (terrain
// and triangle soup), every cutter kind (flat, ball, bull, cone, profile, disc), random query points inside, on the
// edge of and outside the mesh. The batch must equal the scalar result bit for bit (tolerance 0, -infinity where
// nothing is under the cutter) for every thread count; the counters must add up.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "lithocam/dropcutter.hpp"
#include "lithocam/pathdrop.hpp"

using namespace lithocam;

namespace {

bool same_bits(double a, double b) { return std::memcmp(&a, &b, sizeof(double)) == 0; }

std::vector<Tri> terrain(lcheck::Gen& g, int n, double s) {
    std::vector<Tri> tris;
    double ph = g.uniform(0, 6.3), fa = g.uniform(0.1, 0.5), fb = g.uniform(0.1, 0.5);
    auto h = [&](int i, int j) { return 2 * std::sin(fa * i + ph) * std::cos(fb * j) + 0.03 * i; };
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            P3 a{i * s, j * s, h(i, j)}, b{(i + 1) * s, j * s, h(i + 1, j)};
            P3 c{(i + 1) * s, (j + 1) * s, h(i + 1, j + 1)}, d{i * s, (j + 1) * s, h(i, j + 1)};
            tris.push_back({a, b, c});
            tris.push_back({a, c, d});
        }
    return tris;
}

std::vector<Tri> soup(lcheck::Gen& g, int n, double span) {
    std::vector<Tri> tris;
    for (int k = 0; k < n; ++k) {
        P3 c{g.uniform(0, span), g.uniform(0, span), g.uniform(-3, 3)};
        auto v = [&]() { return P3{c.x + g.uniform(-2, 2), c.y + g.uniform(-2, 2), c.z + g.uniform(-2, 2)}; };
        tris.push_back({v(), v(), v()});
    }
    return tris;
}

}  // namespace

int main() {
    long cases = 0;
    lcheck::Gen gen(115);
    std::vector<Cutter> cs = {Cutter{CutterKind::Flat, 1.5}, Cutter{CutterKind::Ball, 2.0},
                              Cutter{CutterKind::Bull, 2.5, 0.7}, Cutter{CutterKind::Cone, 2.0, 0.0, 0.6},
                              tapered_cutter(2.0, 0.3, 0.4, 0.25), burr_cutter("flame", 1.5, 4.0, 0.0),
                              disc_cutter(5.0, 0.5, 0.7)};
    long points = 0, mismatches = 0;
    for (int m = 0; m < 6; ++m) {
        std::vector<Tri> tris = m % 2 ? soup(gen, 300, 30) : terrain(gen, 24, 1.25);
        TriMesh mesh(tris);
        for (const Cutter& c : cs) {
            const int n = 1500;
            std::vector<double> xs(n), ys(n);
            for (int k = 0; k < n; ++k) {
                xs[k] = gen.uniform(-5, 35);
                ys[k] = gen.uniform(-5, 35);
            }
            std::vector<double> ref(n);
            for (int k = 0; k < n; ++k) ref[k] = drop_cutter(c, mesh, xs[k], ys[k]);
            for (int t : {1, 2, 3, 4, 0}) {
                reset_drop_counters();
                std::vector<double> got = drop_cutter_batch(c, mesh, xs, ys, t);
                DropCounters dc = drop_counters();
                long bad = 0;
                for (int k = 0; k < n; ++k) bad += !same_bits(got[k], ref[k]);
                mismatches += bad;
                points += n;
                lcheck::expect(bad == 0, "batch equals scalar bit for bit",
                               "cutter " + std::to_string(static_cast<int>(c.kind)) + " threads " + std::to_string(t) +
                                   ": " + std::to_string(bad) + " differ");
                lcheck::expect(dc.queries == static_cast<unsigned long long>(n), "query counter counts every point");
                ++cases;
            }
            // grid
            std::vector<double> gx, gy;
            for (int i = 0; i < 37; ++i) gx.push_back(-3 + i * 0.9);
            for (int j = 0; j < 29; ++j) gy.push_back(-2 + j * 1.1);
            std::vector<double> grid = drop_cutter_grid(c, mesh, gx, gy, 3);
            long bad = 0;
            for (std::size_t j = 0; j < gy.size(); ++j)
                for (std::size_t i = 0; i < gx.size(); ++i)
                    bad += !same_bits(grid[j * gx.size() + i], drop_cutter(c, mesh, gx[i], gy[j]));
            lcheck::expect(bad == 0, "grid equals scalar bit for bit");
            ++cases;
        }
    }
    // zigzag_threaded: the passes of zigzag, bit for bit, for every thread count
    long zz_points = 0, zz_bad = 0;
    for (int m = 0; m < 3; ++m) {
        TriMesh mesh(terrain(gen, 30, 1.0));
        for (const Cutter& c : {cs[1], cs[2], cs[4]}) {
            PathParams pp;
            pp.max_step = 0.8;
            pp.min_step = 0.01;
            pp.tol = 0.005;
            pp.floor = -7.0;
            auto ref = zigzag(c, mesh, -2, 32, -2, 32, 0.9, pp);
            for (int t : {1, 2, 5, 0}) {
                auto got = zigzag_threaded(c, mesh, -2, 32, -2, 32, 0.9, pp, t);
                bool same = got.size() == ref.size();
                for (std::size_t i = 0; same && i < ref.size(); ++i) {
                    same = got[i].size() == ref[i].size();
                    for (std::size_t k = 0; same && k < ref[i].size(); ++k) {
                        const CLPoint &a = got[i][k], &b = ref[i][k];
                        same = same_bits(a.x, b.x) && same_bits(a.y, b.y) && same_bits(a.z, b.z) && a.contact == b.contact;
                        ++zz_points;
                    }
                }
                zz_bad += !same;
                lcheck::expect(same, "zigzag_threaded equals zigzag bit for bit", "threads " + std::to_string(t));
                ++cases;
            }
        }
    }
    std::printf("zigzag_threaded vs zigzag: %ld CL points compared, %ld runs differ\n", zz_points, zz_bad);
    // empty mesh and empty batch
    {
        TriMesh empty(std::vector<Tri>{});
        std::vector<double> got = drop_cutter_batch(cs[1], empty, {1.0, 2.0}, {3.0, 4.0}, 2);
        lcheck::expect(std::isinf(got[0]) && got[0] < 0 && std::isinf(got[1]), "empty mesh gives -infinity");
        lcheck::expect(drop_cutter_batch(cs[1], empty, {}, {}, 4).empty(), "empty batch");
        bool threw = false;
        try {
            drop_cutter_batch(cs[1], empty, {1.0}, {}, 1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        lcheck::expect(threw, "length mismatch throws");
        cases += 3;
    }
    std::printf("batch vs scalar: %ld points compared, %ld differ (max error 0 required, any sign)\n", points, mismatches);
    return lcheck::finish("dropcutter_batch", cases);
}
