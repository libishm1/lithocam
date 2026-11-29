// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Differential test of the Z-map kernel (closed-form envelopes and the tolerance-stopped golden section) against the
// kernel before 2026-11-15 (cut_move_reference: golden section to a 1e-14 bracket on every cell).
//
// For random moves (sloped, horizontal, vertical, short, steep) and every cutter shape (flat, ball, bull, cone,
// profile: tapered ball, bull taper, flame burr, cone burr, and the drop-cutter models of the stone and wood tool
// libraries) both kernels cut the same stock; per cell, diff = new - reference:
//   diff > 0  the new stock is higher (less removed): bounded by the map tolerance zmap_tolerance plus rounding;
//   diff < 0  the new stock is deeper (more removed than the reference): must stay within OVER (rounding only),
//             because a deeper simulated stock would hide a real gouge's absence or invent one.
// The threaded cut_passes must equal the serial one bit for bit for every thread count.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.hpp"
#include "lithocam/tools.hpp"
#include "lithocam/zmap.hpp"

using namespace lithocam;

namespace {

constexpr double OVER = 1e-9;      // largest allowed over-removal against the reference (model units, mm)
constexpr double ROUND = 1e-9;     // rounding allowance on top of the tolerance for under-removal

struct Named {
    std::string name;
    Cutter c;
};

std::vector<Named> cutters() {
    std::vector<Named> v;
    v.push_back({"flat R3", Cutter{CutterKind::Flat, 3.0}});
    v.push_back({"ball R3", Cutter{CutterKind::Ball, 3.0}});
    v.push_back({"ball R0.5", Cutter{CutterKind::Ball, 0.5}});
    v.push_back({"bull R4 r1.5", Cutter{CutterKind::Bull, 4.0, 1.5}});
    v.push_back({"bull R4 r4", Cutter{CutterKind::Bull, 4.0, 4.0}});
    v.push_back({"cone R4 30deg", Cutter{CutterKind::Cone, 4.0, 0.0, 0.5235987755982988}});
    v.push_back({"cone R3 60deg", Cutter{CutterKind::Cone, 3.0, 0.0, 1.0471975511965976}});
    v.push_back({"tapered ball", tapered_cutter(4.0, 0.0, 1.0, 0.2)});
    v.push_back({"bull taper", tapered_cutter(5.0, 1.0, 0.8, 0.3)});
    v.push_back({"flame burr", burr_cutter("flame", 3.0, 8.0, 0.0)});
    v.push_back({"cone burr", burr_cutter("cone", 3.0, 4.0, 0.0)});
    v.push_back({"cylinder burr", burr_cutter("cylinder", 3.0, 6.0, 0.7)});
    for (const ToolLibrary& lib : {stone_tool_library(), wood_tool_library()})
        for (const Tool& t : lib.tools)
            if (has_cutter(t)) {
                Cutter c = cutter_of(t);
                if (c.kind != CutterKind::Disc) v.push_back({"tool " + t.id, c});
            }
    return v;
}

struct Diff {
    double over = 0, under = 0;   // largest (reference - new) and (new - reference), both >= 0
    long cells = 0, differing = 0;
};

void compare(const ZMap& fresh, const ZMap& ref, Diff& d) {
    for (std::size_t k = 0; k < ref.z.size(); ++k) {
        double e = fresh.z[k] - ref.z[k];
        d.over = std::max(d.over, -e);
        d.under = std::max(d.under, e);
        d.differing += e != 0;
        ++d.cells;
    }
}

}  // namespace

int main(int argc, char** argv) {
    long cases = 0;
    const bool verbose = argc > 1 && std::strcmp(argv[1], "-v") == 0;
    lcheck::Gen gen(20261115);
    const auto cs = cutters();
    double worst_over = 0, worst_under = 0;
    // 1) random moves, every cutter, compared cell by cell
    for (const Named& nc : cs) {
        const Cutter& c = nc.c;
        const double R = c.radius;
        Diff d;
        ZMapCounters before = zmap_counters();
        unsigned long long ref_iters = 0, new_iters = 0, ref_evals = 0, new_evals = 0;
        // the library tools are large (radii up to tens of mm): fewer, coarser trials keep the reference affordable
        const bool tool = nc.name.rfind("tool ", 0) == 0;
        for (int trial = 0; trial < (tool ? 3 : 20); ++trial) {
            const double cell = tool ? gen.uniform(0.3, 0.6) : gen.uniform(0.05, 0.5);
            ZMap a = make_stock(-12, 12, -12, 12, cell, 5.0);
            ZMap b = a;
            for (int k = 0; k < 6; ++k) {
                CLPoint p{gen.uniform(-10, 10), gen.uniform(-10, 10), gen.uniform(-3, 3), true};
                CLPoint q{gen.uniform(-10, 10), gen.uniform(-10, 10), gen.uniform(-3, 3), true};
                switch (gen.integer(0, 6)) {
                    case 0: q.z = p.z; break;                                  // horizontal
                    case 1: q.x = p.x; q.y = p.y; break;                       // vertical (plunge)
                    case 2: q.x = p.x + gen.uniform(-1e-3, 1e-3); q.y = p.y; break;   // nearly vertical, steep
                    case 3: q.z = p.z + gen.uniform(-1e-9, 1e-9); break;       // nearly horizontal
                    case 4: q.x = p.x + gen.uniform(-0.3, 0.3) * R; q.y = p.y + gen.uniform(-0.3, 0.3) * R; break;  // short
                    default: break;                                            // general slope
                }
                ZMapCounters c0 = zmap_counters();
                cut_move_reference(a, c, p, q);
                ZMapCounters c1 = zmap_counters();
                cut_move(b, c, p, q);
                ZMapCounters c2 = zmap_counters();
                ref_iters += c1.golden_iterations - c0.golden_iterations;
                new_iters += c2.golden_iterations - c1.golden_iterations;
                ref_evals += c1.g_evals - c0.g_evals;
                new_evals += c2.g_evals - c1.g_evals;
            }
            Diff dt;
            compare(b, a, dt);
            const double tol = zmap_tolerance(b);
            lcheck::expect(dt.over <= OVER, "new kernel never removes more than the reference (beyond rounding)",
                           nc.name + " over " + std::to_string(dt.over));
            lcheck::expect(dt.under <= tol + ROUND, "new kernel within the map tolerance above the reference",
                           nc.name + " under " + std::to_string(dt.under) + " tol " + std::to_string(tol));
            d.over = std::max(d.over, dt.over);
            d.under = std::max(d.under, dt.under);
            d.cells += dt.cells;
            d.differing += dt.differing;
            ++cases;
        }
        ZMapCounters after = zmap_counters();
        worst_over = std::max(worst_over, d.over);
        worst_under = std::max(worst_under, d.under);
        if (verbose || d.over > 0 || d.under > 0)
            std::printf("%-28s max over-removal %.3e  max under-removal %.3e  cells differing %ld of %ld  "
                        "g evals %llu -> %llu  golden iterations %llu -> %llu  closed-form cells %llu\n",
                        nc.name.c_str(), d.over, d.under, d.differing, d.cells, ref_evals, new_evals, ref_iters,
                        new_iters, after.closed_form_cells - before.closed_form_cells);
    }
    std::printf("all cutters: max over-removal (reference - new) %.3e, max under-removal (new - reference) %.3e\n",
                worst_over, worst_under);
    // 2) a requested tolerance is honoured: a coarse tolerance stays within it, never below the reference
    {
        Cutter c{CutterKind::Bull, 4.0, 1.5};
        for (double tol : {1e-3, 1e-5}) {
            ZMap a = make_stock(-12, 12, -12, 12, 0.1, 5.0);
            ZMap b = a;
            b.tol = tol;
            for (int k = 0; k < 20; ++k) {
                CLPoint p{gen.uniform(-10, 10), gen.uniform(-10, 10), gen.uniform(-3, 3), true};
                CLPoint q{gen.uniform(-10, 10), gen.uniform(-10, 10), gen.uniform(-3, 3), true};
                cut_move_reference(a, c, p, q);
                cut_move(b, c, p, q);
            }
            Diff d;
            compare(b, a, d);
            std::printf("bull, requested tolerance %.0e: over-removal %.3e, under-removal %.3e\n", tol, d.over, d.under);
            lcheck::expect(d.over <= OVER && d.under <= tol + ROUND, "requested tolerance honoured");
            ++cases;
        }
    }
    // 3) threads: cut_passes_threaded equals cut_passes bit for bit
    for (const Named& nc : {cs[1], cs[3], cs[7]}) {
        std::vector<std::vector<CLPoint>> passes;
        for (int p = 0; p < 12; ++p) {
            std::vector<CLPoint> pass;
            for (int k = 0; k < 25; ++k)
                pass.push_back({gen.uniform(-11, 11), gen.uniform(-11, 11), gen.uniform(-2, 2), k % 9 != 4});
            passes.push_back(pass);
        }
        ZMap serial = make_stock(-12, 12, -12, 12, 0.07, 5.0);
        cut_passes(serial, nc.c, passes);
        for (int t : {1, 2, 3, 4, 7, 0}) {
            ZMap par = make_stock(-12, 12, -12, 12, 0.07, 5.0);
            cut_passes_threaded(par, nc.c, passes, t);
            bool same = par.z.size() == serial.z.size() &&
                        std::memcmp(par.z.data(), serial.z.data(), serial.z.size() * sizeof(double)) == 0;
            lcheck::expect(same, "threaded cut_passes equals serial bit for bit", nc.name + " threads " + std::to_string(t));
            ++cases;
        }
    }
    // 4) counters move
    {
        reset_zmap_counters();
        ZMap s = make_stock(0, 10, 0, 10, 0.5, 1.0);
        cut_move(s, Cutter{CutterKind::Ball, 2.0}, {1, 1, 0, true}, {9, 9, 0.5, true});
        ZMapCounters z = zmap_counters();
        lcheck::expect(z.moves == 1 && z.cells_touched > 0 && z.cells_scanned >= z.cells_touched &&
                           z.closed_form_cells == z.cells_touched && z.golden_iterations == 0,
                       "counters: one ball move, all touched cells closed form");
        ++cases;
    }
    return lcheck::finish("zmap_fast", cases);
}
