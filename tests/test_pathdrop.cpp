// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Property tests for the adaptive path drop-cutter:
//   chord:     between kept points, the CL height (drop-cutter, sampled densely: every 0.02 units and at least 24
//              samples per chord) never rises more than tol above the straight run (no gouge beyond tol), on smooth
//              terrain and on terrain with steep 3-unit steps (slope 2.4), for ball, flat, bull and cone cutters;
//   wall:      on terrain with a vertical 3-unit wall, where the CL height of some cutters jumps, the only chords
//              that rise more than tol are at most min_step / 1000 long and straddle the jump (pathdrop.hpp);
//   endpoints: the first and last points are the line's ends
//   economy:   fewer points than a dense pass at min_step
//   zigzag:    passes alternate direction and are `stepover` apart
// The side that leaves stock (chord above the CL surface) is probed at the quarter points only and is printed, not
// asserted.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "check.hpp"
#include "lithocam/pathdrop.hpp"
#include "lithocam/scallop.hpp"

using namespace lithocam;

namespace {

std::vector<Tri> terrain(int G, double S, int seed, bool steps) {
    std::vector<Tri> tris;
    auto h = [&](int i, int j) {
        double x = i * S, y = j * S;
        double z = 4 * std::sin(0.13 * x + seed) * std::cos(0.09 * y) + 0.03 * x;
        if (steps && x > 20 && x < 26) z += 3.0;
        return z;
    };
    for (int i = 0; i < G; ++i)
        for (int j = 0; j < G; ++j) {
            P3 a{i * S, j * S, h(i, j)}, b{(i + 1) * S, j * S, h(i + 1, j)};
            P3 c{(i + 1) * S, (j + 1) * S, h(i + 1, j + 1)}, d{i * S, (j + 1) * S, h(i, j + 1)};
            tris.push_back({a, b, c});
            tris.push_back({a, c, d});
        }
    return tris;
}

// Flat floor z = 0 for x < 20 and a plateau z = 3 for x > 20, joined by a vertical wall at x = 20 (two vertical
// triangles per strip), over y in [0, 50].
std::vector<Tri> wall_terrain() {
    std::vector<Tri> tris;
    const double S = 1.25;
    for (int j = 0; j < 40; ++j) {
        const double y0 = j * S, y1 = (j + 1) * S;
        for (int i = 0; i < 40; ++i) {
            const double x0 = i * S, x1 = (i + 1) * S, z = x0 < 20 ? 0.0 : 3.0;
            tris.push_back({{x0, y0, z}, {x1, y0, z}, {x1, y1, z}});
            tris.push_back({{x0, y0, z}, {x1, y1, z}, {x0, y1, z}});
        }
        tris.push_back({{20, y0, 0}, {20, y1, 0}, {20, y1, 3}});
        tris.push_back({{20, y0, 0}, {20, y1, 3}, {20, y0, 3}});
    }
    return tris;
}

struct Excess {
    double above = 0, below = 0;    // CL above the chord (gouge side), chord above the CL (stock side)
};

// Dense comparison of each chord with the drop-cutter; calls on_chord(i, excess above) for each chord.
template <class F>
Excess dense_check(const Cutter& c, const TriMesh& mesh, const std::vector<CLPoint>& pts, double y, F on_chord) {
    Excess e;
    for (std::size_t i = 1; i < pts.size(); ++i) {
        const CLPoint &a = pts[i - 1], &b = pts[i];
        const int n = std::max(24, static_cast<int>(std::ceil(std::fabs(b.x - a.x) / 0.02)));
        double up = 0;
        for (int s = 1; s < n; ++s) {
            const double t = static_cast<double>(s) / n;
            const double z = drop_cutter(c, mesh, a.x + t * (b.x - a.x), y);
            const double L = a.z + t * (b.z - a.z);
            up = std::max(up, z - L);
            e.below = std::max(e.below, L - z);
        }
        e.above = std::max(e.above, up);
        on_chord(i, up);
    }
    return e;
}

Cutter cutter_k(int k) {
    return k == 0 ? Cutter{CutterKind::Ball, 3} : k == 1 ? Cutter{CutterKind::Flat, 2.5}
         : k == 2 ? Cutter{CutterKind::Bull, 3, 1} : Cutter{CutterKind::Cone, 3, 0, 0.6};
}

}  // namespace

int main() {
    lcheck::Gen g(712);
    long cases = 0;
    Excess smooth, stepped;
    const double slack = 1e-12;    // rounding of the drop-cutter heights (values of a few units)
    for (int m = 0; m < 6; ++m) {
        for (bool steps : {false, true}) {
            auto tris = terrain(40, 1.25, m, steps);
            TriMesh mesh(tris);
            for (int k = 0; k < 4; ++k) {
                const Cutter c = cutter_k(k);
                PathParams p;
                p.max_step = 2.0;
                p.min_step = 0.01;
                p.tol = 0.01;
                double y = g.uniform(5, 45);
                auto pts = adaptive_line(c, mesh, 2, y, 48, y, p);
                lcheck::expect(std::fabs(pts.front().x - 2) < 1e-12 && std::fabs(pts.back().x - 48) < 1e-12,
                               "endpoints");
                lcheck::expect(pts.size() < static_cast<std::size_t>((48 - 2) / p.min_step), "economy");
                const Excess e = dense_check(c, mesh, pts, y, [](std::size_t, double) {});
                Excess& acc = steps ? stepped : smooth;
                acc.above = std::max(acc.above, e.above);
                acc.below = std::max(acc.below, e.below);
                char buf[160];
                std::snprintf(buf, sizeof buf, "%s terrain, cutter %d, y %.3f: the CL rises %.6g above a chord",
                              steps ? "stepped" : "smooth", k, y, e.above);
                lcheck::expect(e.above <= p.tol + slack, "chord: CL surface more than tol above a straight run", buf);
                ++cases;
            }
        }
    }
    // a vertical wall: the flat and bull CL heights jump there, the ball and cone heights do not
    double wall_worst = 0;
    long jump_chords = 0;
    {
        auto tris = wall_terrain();
        TriMesh mesh(tris);
        for (int k = 0; k < 4; ++k)
            for (bool forward : {true, false}) {
                const Cutter c = cutter_k(k);
                PathParams p;
                p.max_step = 2.0;
                p.min_step = 0.01;
                p.tol = 0.01;
                const double y = 17.3;
                auto pts = forward ? adaptive_line(c, mesh, 2, y, 48, y, p) : adaptive_line(c, mesh, 48, y, 2, y, p);
                long over = 0;
                dense_check(c, mesh, pts, y, [&](std::size_t i, double up) {
                    if (up <= p.tol + slack) return;
                    ++over;
                    wall_worst = std::max(wall_worst, up);
                    const CLPoint &a = pts[i - 1], &b = pts[i];
                    const double len = std::hypot(b.x - a.x, b.y - a.y);
                    char buf[160];
                    std::snprintf(buf, sizeof buf, "cutter %d, chord %.9f..%.9f (length %.3g), rises %.4g", k, a.x,
                                  b.x, len, up);
                    lcheck::expect(len <= p.min_step * 1e-3 * (1 + 1e-9), "wall: a long chord rises more than tol",
                                   buf);
                    lcheck::expect(std::fabs(b.z - a.z) > p.tol, "wall: a chord over tol does not straddle a jump",
                                   buf);
                });
                jump_chords += over;
                // where the height jumps, kept points lie on both sides of it at most min_step / 1000 apart (the chord
                // across the jump may rise above tol right after the jump, or lie above the CL when it ends there)
                long across = 0;
                for (std::size_t i = 1; i < pts.size(); ++i)
                    if (std::fabs(pts[i].z - pts[i - 1].z) > 1.0 &&
                        std::hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y) <= p.min_step * 1e-3 * (1 + 1e-9))
                        ++across;
                const bool jumps = k == 1 || k == 2;
                lcheck::expect(jumps ? over <= 1 && across == 1 : over == 0 && across == 0,
                               "wall: one short chord across each jump, no chord over tol elsewhere");
                ++cases;
            }
    }
    // zigzag with the scallop-derived stepover
    {
        auto tris = terrain(30, 1.0, 1, false);
        TriMesh mesh(tris);
        Cutter c{CutterKind::Ball, 3};
        double so = max_stepover(3.0, 0.05);
        PathParams p;
        auto passes = zigzag(c, mesh, 1, 29, 1, 29, so, p);
        lcheck::expect(passes.size() >= 2, "zigzag passes");
        for (std::size_t i = 0; i + 1 < passes.size(); ++i) {
            bool fwd = passes[i].front().x < passes[i].back().x, fwd2 = passes[i + 1].front().x < passes[i + 1].back().x;
            lcheck::expect(fwd != fwd2, "zigzag alternates");
            double dy = passes[i + 1].front().y - passes[i].front().y;
            lcheck::expect(i + 2 == passes.size() || std::fabs(dy - so) < 1e-9, "zigzag stepover");
            ++cases;
        }
    }
    std::printf("pathdrop (tol 0.01): CL above a chord at most %.5g smooth, %.5g with 3-unit steps; chord above the CL "
                "(stock side, probed only) %.5g and %.5g; vertical wall: %ld chords over tol, each <= min_step / 1000 "
                "and across the jump (worst %.4g)\n",
                smooth.above, stepped.above, smooth.below, stepped.below, jump_chords, wall_worst);
    return lcheck::finish("pathdrop", cases);
}
