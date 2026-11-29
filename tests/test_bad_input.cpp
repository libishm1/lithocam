// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Property tests for argument checks at the public C++ boundary (review finding 8, 2026-11-24): bad numbers must
// throw std::invalid_argument naming the argument, never reach undefined behaviour (run under AddressSanitizer and
// UndefinedBehaviorSanitizer with float-cast-overflow), and good numbers must still work.
//   make_stock:   throws exactly when an extent or the cell is not finite, cell <= 0, max < min, or the grid exceeds
//                 kZMapMaxSide or kZMapMaxCells; otherwise nx = floor((xmax - xmin) / cell) + 1 and z.size() = nx ny
//   ZMap users:   cut_move, cut_passes, cut_passes_threaded, target_heights, deviation and zmap_mesh refuse a ZMap
//                 whose fields disagree, a bad cutter and non-finite CL points, and leave the stock unchanged; a move
//                 far outside the map is legal and changes nothing
//   paths:        adaptive_line, zigzag and zigzag_threaded refuse max_step, min_step, tol and stepover that are 0,
//                 negative, NaN, infinite or too small for the sample limit, non-finite coordinates and max < min
//   others:       drop_cutter (non-finite x, y), TriMesh (non-finite vertices, NaN or infinite cell), kerf_path_convex (infinite kerf, tiny
//                 max_overcut), mesh_volume and write_stl (bad triangle indices)
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "lithocam/kerf.hpp"
#include "lithocam/pathdrop.hpp"
#include "lithocam/zmap.hpp"

using namespace lithocam;

namespace {

const double NaN = std::numeric_limits<double>::quiet_NaN();
const double INF = std::numeric_limits<double>::infinity();

long cases = 0;

// fn must throw std::invalid_argument (or std::domain_error where the module uses it) whose message contains `name`.
template <class E = std::invalid_argument>
void expect_throw(const std::function<void()>& fn, const std::string& name, const std::string& what) {
    ++cases;
    try {
        fn();
    } catch (const E& e) {
        lcheck::expect(std::string(e.what()).find(name) != std::string::npos, "message names the argument",
                       what + ": '" + e.what() + "' lacks '" + name + "'");
        return;
    } catch (const std::exception& e) {
        lcheck::expect(false, "wrong exception type", what + ": " + e.what());
        return;
    }
    lcheck::expect(false, "bad input accepted", what);
}

void expect_ok(const std::function<void()>& fn, const std::string& what) {
    ++cases;
    try {
        fn();
    } catch (const std::exception& e) {
        lcheck::expect(false, "good input refused", what + ": " + e.what());
    }
}

std::vector<Tri> bump() {
    std::vector<Tri> t;
    for (int i = 0; i < 10; ++i)
        for (int j = 0; j < 10; ++j) {
            auto h = [](double x, double y) { return 2.0 * std::exp(-((x - 5) * (x - 5) + (y - 5) * (y - 5)) / 8.0); };
            P3 a{double(i), double(j), h(i, j)}, b{i + 1.0, double(j), h(i + 1, j)};
            P3 c{i + 1.0, j + 1.0, h(i + 1, j + 1)}, d{double(i), j + 1.0, h(i, j + 1)};
            t.push_back({a, b, c});
            t.push_back({a, c, d});
        }
    return t;
}

std::string num(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%g", v);
    return b;
}

}  // namespace

int main() {
    lcheck::Gen g(8);
    // ---------------------------------------------------------------- make_stock: the review's probes
    for (double cell : {0.0, -1.0, NaN, 1e-9, INF, -INF, 5e-324})
        expect_throw([&] { make_stock(0, 10, 0, 10, cell, 5); }, "cell", "make_stock cell " + num(cell));
    expect_throw([] { make_stock(0, -10, 0, 10, 1, 5); }, "xmax", "make_stock xmax < xmin");
    expect_throw([] { make_stock(0, 10, 0, -10, 1, 5); }, "ymax", "make_stock ymax < ymin");
    expect_throw([] { make_stock(NaN, 10, 0, 10, 1, 5); }, "xmin", "make_stock xmin NaN");
    expect_throw([] { make_stock(0, INF, 0, 10, 1, 5); }, "xmax", "make_stock xmax inf");
    expect_throw([] { make_stock(-1e308, 1e308, 0, 10, 1e300, 5); }, "xmax", "make_stock span overflows");
    expect_throw([] { make_stock(0, 10, 0, 10, 1, NaN); }, "z_top", "make_stock z_top NaN");
    expect_throw([] { make_stock(0, 1e9, 0, 0, 1, 0); }, "cell", "make_stock more than 2^28 columns");
    expect_throw([] { make_stock(0, 1e5, 0, 1e5, 1, 0); }, "cell", "make_stock more than 2^30 cells");
    expect_ok([] {
        ZMap s = make_stock(0, 10, 0, 10, 1, 5);
        lcheck::expect(s.nx == 11 && s.ny == 11 && s.z.size() == 121, "make_stock 0..10 by 1 is 11 x 11");
    }, "make_stock cell 1");
    expect_ok([] {
        ZMap s = make_stock(3, 3, -2, -2, 0.5, 1);
        lcheck::expect(s.nx == 1 && s.ny == 1 && s.z.size() == 1, "a point stock is one cell");
    }, "make_stock xmax == xmin");
    // property: random mixes of good and bad numbers throw exactly when one is bad, else give the stated grid
    const double pool[] = {0.0, -1.0, NaN, INF, -INF, 1e-9, 0.25, 1.0, 3.5, -7.0, 40.0, 1e6};
    for (int k = 0; k < 4000; ++k) {
        const double x0 = g.integer(0, 3) ? g.uniform(-50, 50) : pool[g.integer(0, 11)];
        const double x1 = g.integer(0, 3) ? x0 + g.uniform(-5, 60) : pool[g.integer(0, 11)];
        const double y0 = g.integer(0, 3) ? g.uniform(-50, 50) : pool[g.integer(0, 11)];
        const double y1 = g.integer(0, 3) ? y0 + g.uniform(-5, 60) : pool[g.integer(0, 11)];
        const double cell = g.integer(0, 2) ? g.uniform(0.05, 4) : pool[g.integer(0, 11)];
        const double zt = g.integer(0, 9) ? g.uniform(-5, 5) : pool[g.integer(0, 4)];
        const bool finite = std::isfinite(x0) && std::isfinite(x1) && std::isfinite(y0) && std::isfinite(y1) &&
                            std::isfinite(cell) && std::isfinite(zt) && std::isfinite(x1 - x0) &&
                            std::isfinite(y1 - y0);
        const double nxd = finite && cell > 0 ? std::floor((x1 - x0) / cell) + 1 : 0;
        const double nyd = finite && cell > 0 ? std::floor((y1 - y0) / cell) + 1 : 0;
        const bool good = finite && cell > 0 && x1 >= x0 && y1 >= y0 && nxd <= double(kZMapMaxSide) &&
                          nyd <= double(kZMapMaxSide) && nxd * nyd <= double(kZMapMaxCells);
        ++cases;
        try {
            if (good && nxd * nyd > 4e6) continue;   // legal but large: not allocated here
            ZMap s = make_stock(x0, x1, y0, y1, cell, zt);
            lcheck::expect(good, "make_stock accepted bad numbers",
                           num(x0) + " " + num(x1) + " " + num(y0) + " " + num(y1) + " " + num(cell) + " " + num(zt));
            lcheck::expect(s.nx == static_cast<int>(nxd) && s.ny == static_cast<int>(nyd) &&
                               s.z.size() == static_cast<std::size_t>(s.nx) * s.ny && s.nx >= 1 && s.ny >= 1,
                           "make_stock grid size");
        } catch (const std::invalid_argument&) {
            lcheck::expect(!good, "make_stock refused good numbers",
                           num(x0) + " " + num(x1) + " " + num(y0) + " " + num(y1) + " " + num(cell));
        }
    }

    // ---------------------------------------------------------------- ZMap users
    const Cutter ball{CutterKind::Ball, 2.0};
    const CLPoint p0{1, 1, 0, true}, p1{8, 6, 0.5, true};
    {
        ZMap s = make_stock(0, 10, 0, 10, 0.5, 5);
        const std::vector<double> before = s.z;
        expect_throw([&] { cut_move(s, ball, {NaN, 1, 0, true}, p1); }, "a", "cut_move NaN point");
        expect_throw([&] { cut_move(s, ball, p0, {1, INF, 0, true}); }, "b", "cut_move infinite point");
        for (double r : {0.0, -1.0, NaN, INF})
            expect_throw([&] { cut_move(s, Cutter{CutterKind::Ball, r}, p0, p1); }, "cutter.radius",
                         "cut_move radius " + num(r));
        expect_throw([&] { cut_move(s, Cutter{CutterKind::Bull, 2, 3}, p0, p1); }, "cutter.corner", "bull corner > R");
        expect_throw([&] { cut_move(s, Cutter{CutterKind::Cone, 2, 0, 0}, p0, p1); }, "cutter.half_angle",
                     "cone half angle 0");
        std::vector<std::vector<CLPoint>> passes{{p0, p1, {5, NaN, 0, true}, {6, 6, 0, true}}};
        expect_throw([&] { cut_passes(s, ball, passes); }, "passes", "cut_passes NaN point in a pass");
        expect_throw([&] { cut_passes_threaded(s, ball, passes, 2); }, "passes", "cut_passes_threaded NaN point");
        passes[0][2].contact = false;            // a point without contact is not used: legal
        passes[0][2].y = NaN;
        ZMap s2 = s;
        expect_ok([&] { cut_passes(s2, ball, passes); }, "cut_passes skips a NaN point without contact");
        lcheck::expect(s.z == before, "refused cuts leave the stock unchanged");
        expect_ok([&] { cut_move(s, ball, {1e300, 1e300, -1e300, true}, {1e300, -1e300, 1e300, true}); },
                  "cut_move far outside the map");
        expect_ok([&] { cut_move(s, ball, {-1e18, 5, 0, true}, {1e18, 5, 0, true}); }, "cut_move across from far away");
        ZMap bad = s;
        bad.nx = 30;                              // z.size() no longer nx * ny
        expect_throw([&] { cut_move(bad, ball, p0, p1); }, "stock.z.size()", "cut_move nx disagrees with z");
        bad = s;
        bad.cell = 0;
        expect_throw([&] { cut_move(bad, ball, p0, p1); }, "stock.cell", "cut_move stock.cell 0");
        bad = s;
        bad.cell = NaN;
        expect_throw([&] { cut_move_reference(bad, ball, p0, p1); }, "stock.cell", "cut_move_reference cell NaN");
        bad = s;
        bad.x0 = INF;
        expect_throw([&] { cut_passes(bad, ball, {{p0, p1}}); }, "stock.x0", "cut_passes x0 inf");
        bad = s;
        bad.ny = -3;
        expect_throw([&] { zmap_mesh(bad, -1); }, "stock.ny", "zmap_mesh ny < 0");
        expect_throw([&] { zmap_mesh(ZMap{}, -1); }, "stock.nx", "zmap_mesh empty stock");
        expect_throw([&] { zmap_mesh(s, NaN); }, "z_bottom", "zmap_mesh z_bottom NaN");
        bad = s;
        bad.tol = NaN;
        expect_throw([&] { cut_move(bad, ball, p0, p1); }, "stock.tol", "cut_move tol NaN");
        ZMap t = make_stock(0, 5, 0, 5, 0.5, 0);
        expect_throw([&] { deviation(s, t, 0, 10, 0, 10); }, "target", "deviation of maps of different sizes");
        bad = s;
        bad.z.pop_back();
        TriMesh mesh(bump());
        expect_throw([&] { target_heights(mesh, bad); }, "stock.z.size()", "target_heights z too short");
        StockMesh sm = zmap_mesh(s, -1);
        expect_ok([&] { mesh_volume(sm); }, "mesh_volume of a stock mesh");
        sm.triangles.push_back(static_cast<int>(sm.vertices.size()));
        sm.triangles.push_back(0);
        sm.triangles.push_back(1);
        expect_throw([&] { mesh_volume(sm); }, "mesh.triangles", "mesh_volume index out of range");
        expect_throw([&] { write_stl(sm, "unused.stl"); }, "mesh.triangles", "write_stl index out of range");
    }

    // ---------------------------------------------------------------- paths: the review's probes and more
    {
        TriMesh mesh(bump());
        auto with = [](double PathParams::*f, double v) {
            PathParams p;
            p.*f = v;
            return p;
        };
        for (double v : {0.0, -1.0, NaN, INF, 1e-300}) {
            expect_throw([&] { adaptive_line(ball, mesh, 0, 5, 10, 5, with(&PathParams::max_step, v)); }, "max_step",
                         "adaptive_line max_step " + num(v));
            expect_throw([&] { zigzag(ball, mesh, 0, 10, 0, 10, 1.0, with(&PathParams::max_step, v)); }, "max_step",
                         "zigzag max_step " + num(v));
            expect_throw([&] { zigzag(ball, mesh, 0, 10, 0, 10, v, PathParams{}); }, "stepover",
                         "zigzag stepover " + num(v));
            expect_throw([&] { zigzag_threaded(ball, mesh, 0, 10, 0, 10, v, PathParams{}, 2); }, "stepover",
                         "zigzag_threaded stepover " + num(v));
        }
        for (double v : {0.0, -1.0, NaN, INF}) {
            expect_throw([&] { adaptive_line(ball, mesh, 0, 5, 10, 5, with(&PathParams::min_step, v)); }, "min_step",
                         "adaptive_line min_step " + num(v));
            expect_throw([&] { adaptive_line(ball, mesh, 0, 5, 10, 5, with(&PathParams::tol, v)); }, "p.tol",
                         "adaptive_line tol " + num(v));
        }
        expect_throw([&] { adaptive_line(ball, mesh, 0, 5, 10, 5, with(&PathParams::floor, NaN)); }, "floor",
                     "adaptive_line floor NaN");
        expect_throw([&] { adaptive_line(ball, mesh, NaN, 5, 10, 5, PathParams{}); }, "x0", "adaptive_line x0 NaN");
        expect_throw([&] { adaptive_line(ball, mesh, 0, 5, 10, -INF, PathParams{}); }, "y1", "adaptive_line y1 -inf");
        expect_throw([&] { adaptive_line(ball, mesh, -1e308, 5, 1e308, 5, PathParams{}); }, "line length",
                     "adaptive_line length overflows");
        expect_throw([&] { adaptive_line(Cutter{CutterKind::Ball, 0}, mesh, 0, 5, 10, 5, PathParams{}); },
                     "cutter.radius", "adaptive_line radius 0");
        expect_throw([&] { zigzag(ball, mesh, 10, 0, 0, 10, 1.0, PathParams{}); }, "xmax", "zigzag xmax < xmin");
        expect_throw([&] { zigzag(ball, mesh, 0, 10, 10, 0, 1.0, PathParams{}); }, "ymax", "zigzag ymax < ymin");
        expect_throw([&] { zigzag_threaded(ball, mesh, 0, 10, NaN, 10, 1.0, PathParams{}, 2); }, "ymin",
                     "zigzag_threaded ymin NaN");
        expect_throw([&] { zigzag(ball, mesh, 0, 10, 0, 1e300, 1e-3, PathParams{}); }, "stepover",
                     "zigzag more than 2^30 passes");
        expect_throw([&] { zigzag(Cutter{CutterKind::Disc, 3, 0, 0, {}, 0.0, 0.0}, mesh, 0, 10, 0, 10, 1.0,
                                  PathParams{}); }, "cutter.thickness", "zigzag disc of thickness 0");
        expect_ok([&] {
            auto pts = adaptive_line(ball, mesh, 10, 5, 0, 5, PathParams{});   // right to left is legal
            lcheck::expect(pts.size() >= 2 && pts.front().x == 10 && pts.back().x == 0, "adaptive_line reversed");
            auto pz = zigzag(ball, mesh, 0, 10, 4, 4, 1.0, PathParams{});      // ymax == ymin: one line (twice)
            lcheck::expect(!pz.empty(), "zigzag with ymax == ymin");
        }, "paths with legal edge values");
    }

    // ---------------------------------------------------------------- other entry points
    {
        TriMesh mesh(bump());
        expect_throw([&] { drop_cutter(ball, mesh, NaN, 1); }, "x", "drop_cutter x NaN");
        expect_throw([&] { drop_cutter(ball, mesh, 1, INF); }, "y", "drop_cutter y inf");
        expect_ok([&] {
            const double z = drop_cutter(ball, mesh, 1e300, -1e300);           // far away: no triangle, no UB
            lcheck::expect(std::isinf(z) && z < 0, "drop_cutter far away is -inf");
        }, "drop_cutter far outside the mesh");
        std::vector<Tri> bad = bump();
        bad[7].b.y = NaN;
        expect_throw([&] { TriMesh m2(bad); }, "TriMesh", "TriMesh NaN vertex");
        expect_throw([&] { TriMesh m2(std::vector<Tri>{{{-1e308, 0, 0}, {1e308, 0, 0}, {0, 1, 0}}}); }, "TriMesh",
                     "TriMesh extent overflows");
        expect_ok([&] { TriMesh m2(bump(), 1e-300); }, "TriMesh with a tiny bin size");
        expect_ok([&] { TriMesh m2(bump(), -1.0); }, "TriMesh cell <= 0 picks a size from the mesh");
        for (double cell : {NaN, INF, -INF})
            expect_throw([&] { TriMesh m2(bump(), cell); }, "cell", "TriMesh cell " + num(cell));
        const std::vector<Vec2> sq{{0, 0}, {4, 0}, {4, 4}, {0, 4}};
        expect_throw<std::domain_error>([&] { kerf_path_convex(sq, INF, 0.1); }, "kerf", "kerf infinite");
        expect_throw<std::domain_error>([&] { kerf_path_convex(sq, 2, NaN); }, "max_overcut", "max_overcut NaN");
        expect_throw<std::domain_error>([&] { kerf_path_convex(sq, 2, 1e-300); }, "max_overcut", "max_overcut tiny");
        expect_throw<std::domain_error>([&] { kerf_path_convex({{0, 0}, {NaN, 0}, {4, 4}}, 2, 0.1); }, "vertex",
                                        "kerf vertex NaN");
    }
    return lcheck::finish("bad_input", cases);
}
