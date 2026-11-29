// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
#include "lithocam/zmap.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "parallel.hpp"
#include "validate.hpp"

namespace lithocam {

ZMap make_stock(double xmin, double xmax, double ymin, double ymax, double cell, double z_top) {
    constexpr const char* fn = "make_stock";
    detail::require_range(fn, "xmin", xmin, "xmax", xmax);
    detail::require_range(fn, "ymin", ymin, "ymax", ymax);
    detail::require_positive(fn, "cell", cell);
    detail::require_finite(fn, "z_top", z_top);
    // column and row counts in double first: no float-to-int conversion of an out-of-range value
    const double nxd = std::floor((xmax - xmin) / cell) + 1, nyd = std::floor((ymax - ymin) / cell) + 1;
    if (!(nxd <= static_cast<double>(kZMapMaxSide)))
        detail::bad_arg(fn, "cell", cell, "gives more than 2^28 columns (kZMapMaxSide)");
    if (!(nyd <= static_cast<double>(kZMapMaxSide)))
        detail::bad_arg(fn, "cell", cell, "gives more than 2^28 rows (kZMapMaxSide)");
    if (!(nxd * nyd <= static_cast<double>(kZMapMaxCells)))
        detail::bad_arg(fn, "cell", cell, "gives more than 2^30 cells (kZMapMaxCells)");
    ZMap m;
    m.cell = cell;
    m.x0 = xmin;
    m.y0 = ymin;
    m.nx = static_cast<int>(nxd);
    m.ny = static_cast<int>(nyd);
    m.z.assign(static_cast<std::size_t>(m.nx) * static_cast<std::size_t>(m.ny), z_top);
    return m;
}

void validate_zmap(const ZMap& s, const char* fn) {
    detail::require_finite(fn, "stock.x0", s.x0);
    detail::require_finite(fn, "stock.y0", s.y0);
    detail::require_positive(fn, "stock.cell", s.cell);
    detail::require_finite(fn, "stock.tol", s.tol);
    if (s.nx < 0 || s.nx > kZMapMaxSide) detail::bad_arg(fn, "stock.nx", s.nx, "must be in [0, 2^28]");
    if (s.ny < 0 || s.ny > kZMapMaxSide) detail::bad_arg(fn, "stock.ny", s.ny, "must be in [0, 2^28]");
    const long long cells = static_cast<long long>(s.nx) * s.ny;
    if (cells > kZMapMaxCells)
        detail::bad_arg(fn, "stock.nx * stock.ny", static_cast<double>(cells), "must be <= 2^30");
    if (s.z.size() != static_cast<std::size_t>(cells))
        detail::bad_arg(fn, "stock.z.size()", static_cast<double>(s.z.size()), "must equal nx * ny");
}

namespace {

std::atomic<unsigned long long> g_moves{0}, g_scanned{0}, g_touched{0}, g_closed{0}, g_evals{0}, g_iters{0};

struct Count {
    unsigned long long scanned = 0, touched = 0, closed = 0, evals = 0, iters = 0;
    void flush() const {
        g_scanned.fetch_add(scanned, std::memory_order_relaxed);
        g_touched.fetch_add(touched, std::memory_order_relaxed);
        g_closed.fetch_add(closed, std::memory_order_relaxed);
        g_evals.fetch_add(evals, std::memory_order_relaxed);
        g_iters.fetch_add(iters, std::memory_order_relaxed);
    }
};

// Index range of the cells a move's discs can cover.
struct Box {
    int i0, i1, j0, j1;
};

// (The index arithmetic stays in double and is clamped before the conversion to int, so a move far outside the map
// gives an empty box, not an out-of-range conversion.)
Box move_box(const ZMap& s, double R, const CLPoint& a, const CLPoint& b) {
    using detail::clamp_index;
    return {clamp_index(std::floor((std::min(a.x, b.x) - R - s.x0) / s.cell), 0, s.nx),
            clamp_index(std::ceil((std::max(a.x, b.x) + R - s.x0) / s.cell), -1, s.nx - 1),
            clamp_index(std::floor((std::min(a.y, b.y) - R - s.y0) / s.cell), 0, s.ny),
            clamp_index(std::ceil((std::max(a.y, b.y) + R - s.y0) / s.cell), -1, s.ny - 1)};
}

void require_point(const char* fn, const char* name, const CLPoint& p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        const double v = !std::isfinite(p.x) ? p.x : !std::isfinite(p.y) ? p.y : p.z;
        detail::bad_arg(fn, name, v, "CL point coordinates must be finite");
    }
}

// The checks every cutting entry point runs before any work.
void check_cut(const char* fn, const ZMap& s, const Cutter& c) {
    validate_zmap(s, fn);
    detail::require_cutter(fn, c);
}

// Every point a move uses (contact, with a contact neighbour) must be finite. Run before the first cut, so a bad
// point leaves the stock unchanged.
void check_passes(const char* fn, const ZMap& s, const Cutter& c, const std::vector<std::vector<CLPoint>>& passes) {
    check_cut(fn, s, c);
    for (const auto& p : passes)
        for (std::size_t k = 0; k < p.size(); ++k) {
            const bool used = p[k].contact && ((k > 0 && p[k - 1].contact) || (k + 1 < p.size() && p[k + 1].contact));
            if (used) require_point(fn, "passes[][]", p[k]);
        }
}

// Lower bound of a convex g on [lo, hi] from its values at the golden-section points lo < x1 < x2 < hi
// (x1 - lo = hi - x2 = phi^2 w, x2 - x1 = phi^3 w, w = hi - lo, phi = 0.618...): on [lo, x1] and [x2, hi] g lies on or
// above the secant through x1, x2 (extended); on [x1, x2] it lies on or above both the secant through lo, x1 and the
// one through x2, hi (each extended). With the golden spacing the spacing cancels out of every slope, so the bound
// divides only by phi and where the two outer secants cross: extending the x1-x2 secant by phi^2 w moves it by
// (g2 - g1) / phi, extending an outer secant across [x1, x2] moves it by phi times its rise.
inline double min2(double a, double b) { return a < b ? a : b; }

// (min2 instead of std::min({...}): MSVC does not reduce the initializer-list form here, and this check runs once per
// golden-section iteration; with it the bull kernel ran slower than the old fixed-bracket search.)
inline double golden_lower_bound(double glo, double g1, double g2, double ghi, double phi) {
    const double d = g2 - g1;
    const double b13 = d >= 0 ? g1 - d / phi : g2 + d / phi;    // [lo, x1] and [x2, hi]: the lower of the two
    // on [x1, x2], u in [0, 1]: A(u) = g1 + u (A1 - g1), B(u) = B0 + u (g2 - B0)
    const double A1 = g1 + phi * (g1 - glo), B0 = g2 - phi * (ghi - g2);
    const double e0 = g1 - B0, e1 = A1 - g2;
    double b2;
    if ((e0 >= 0) == (e1 >= 0)) b2 = e0 >= 0 ? min2(g1, A1) : min2(B0, g2);   // one line on top: its lower end
    else b2 = g1 + e0 / (e0 - e1) * (A1 - g1);                                  // the crossing: min of max(A, B)
    return min2(b13, b2);
}

// cut_move restricted to rows jlo..jhi.
void cut_rows(ZMap& s, const Cutter& c, const CLPoint& a, const CLPoint& b, int jlo, int jhi, Count& n) {
    const double R = c.radius;
    const double dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    const Box bx = move_box(s, R, a, b);
    const int j0 = std::max(bx.j0, jlo), j1 = std::min(bx.j1, jhi);
    if (j0 > j1 || bx.i0 > bx.i1) return;
    n.scanned += static_cast<unsigned long long>(j1 - j0 + 1) * static_cast<unsigned long long>(bx.i1 - bx.i0 + 1);
    const double qa = dx * dx + dy * dy;
    const double phi = 0.5 * (std::sqrt(5.0) - 1.0);
    const double tol = zmap_tolerance(s);
    // the closed form that applies to every cell of this move (Golden: none)
    enum class Form { Vertical, Horizontal, Flat, Ball, Cone, Golden };
    Form form = Form::Golden;
    double cone_k = 0.0;
    if (qa == 0) {
        form = Form::Vertical;
    } else if (dz == 0) {
        form = Form::Horizontal;
    } else if (c.kind == CutterKind::Flat) {
        form = Form::Flat;
    } else if (c.kind == CutterKind::Ball) {
        form = Form::Ball;
    } else if (c.kind == CutterKind::Cone) {
        form = Form::Cone;
        cone_k = 1.0 / std::tan(c.half_angle);
    }
    const double L = std::sqrt(qa), m = qa > 0 ? dz / L : 0.0;
    for (int j = j0; j <= j1; ++j)
        for (int i = bx.i0; i <= bx.i1; ++i) {
            const double x = s.cx(i), y = s.cy(j);
            const double fx = a.x - x, fy = a.y - y;
            double lo = 0, hi = 1, qb = 0, r = 0;
            if (qa > 0) {                            // part of the move whose disc covers (x, y)
                qb = 2 * (fx * dx + fy * dy);
                const double qc = fx * fx + fy * fy - R * R;
                const double disc = qb * qb - 4 * qa * qc;
                if (disc < 0) continue;
                r = std::sqrt(disc);
                lo = std::max(0.0, (-qb - r) / (2 * qa));
                hi = std::min(1.0, (-qb + r) / (2 * qa));
                if (lo > hi) continue;
            } else if (fx * fx + fy * fy > R * R) {
                continue;
            }
            ++n.touched;
            auto g = [&](double t) {
                ++n.evals;
                double px = a.x + t * dx - x, py = a.y + t * dy - y;
                double d = std::min(R, std::sqrt(px * px + py * py));
                return a.z + t * dz + profile(c, d);
            };
            auto clamp = [&](double t) { return std::min(hi, std::max(lo, t)); };
            double best;
            if (hi - lo < 1e-15) {
                best = g(lo);
            } else if (form != Form::Golden) {
                ++n.closed;
                switch (form) {
                    case Form::Horizontal:           // closest approach
                        best = g(clamp(-qb / (2 * qa)));
                        break;
                    case Form::Ball:                 // t* = tc + v* / L, rho = r / (2 L)
                        best = g(clamp((-qb - dz * r / std::sqrt(qa + dz * dz)) / (2 * qa)));
                        break;
                    case Form::Cone:
                        if (std::fabs(m) < cone_k) {
                            const double e = std::sqrt(std::max(0.0, R * R - r * r / (4 * qa)));   // closest xy distance
                            const double v = -m * e / std::sqrt(cone_k * cone_k - m * m);
                            best = g(clamp(-qb / (2 * qa) + v / L));
                        } else {
                            best = std::min(g(lo), g(hi));
                        }
                        break;
                    default:                         // Vertical, Flat: g is monotone in t
                        best = std::min(g(lo), g(hi));
                }
            } else {
                double glo = g(lo), ghi = g(hi);
                double x1 = hi - phi * (hi - lo), x2 = lo + phi * (hi - lo), g1 = g(x1), g2 = g(x2);
                for (int k = 0; k < 80 && hi - lo > 1e-14; ++k) {
                    if (min2(min2(glo, ghi), min2(g1, g2)) - golden_lower_bound(glo, g1, g2, ghi, phi) <= tol)
                        break;
                    ++n.iters;
                    if (g1 > g2) { lo = x1; glo = g1; x1 = x2; g1 = g2; x2 = lo + phi * (hi - lo); g2 = g(x2); }
                    else         { hi = x2; ghi = g2; x2 = x1; g2 = g1; x1 = hi - phi * (hi - lo); g1 = g(x1); }
                }
                best = std::min({glo, g1, g2, ghi});
            }
            double& h = s.at(i, j);
            if (best < h) h = best;
        }
}

}  // namespace

double zmap_tolerance(const ZMap& s) { return s.tol > 0 ? s.tol : kZMapTolFraction * s.cell; }

void cut_move(ZMap& s, const Cutter& c, const CLPoint& a, const CLPoint& b) {
    check_cut("cut_move", s, c);
    require_point("cut_move", "a", a);
    require_point("cut_move", "b", b);
    Count n;
    cut_rows(s, c, a, b, 0, s.ny - 1, n);
    g_moves.fetch_add(1, std::memory_order_relaxed);
    n.flush();
}

void cut_move_reference(ZMap& s, const Cutter& c, const CLPoint& a, const CLPoint& b) {
    check_cut("cut_move_reference", s, c);
    require_point("cut_move_reference", "a", a);
    require_point("cut_move_reference", "b", b);
    Count n;
    const double R = c.radius;
    double dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
    const Box bx = move_box(s, R, a, b);
    if (bx.j0 <= bx.j1 && bx.i0 <= bx.i1)
        n.scanned = static_cast<unsigned long long>(bx.j1 - bx.j0 + 1) * static_cast<unsigned long long>(bx.i1 - bx.i0 + 1);
    double qa = dx * dx + dy * dy;
    const double phi = 0.5 * (std::sqrt(5.0) - 1.0);
    for (int j = bx.j0; j <= bx.j1; ++j)
        for (int i = bx.i0; i <= bx.i1; ++i) {
            double x = s.cx(i), y = s.cy(j);
            double fx = a.x - x, fy = a.y - y;
            double lo = 0, hi = 1;
            if (qa > 0) {                            // part of the move whose disc covers (x, y)
                double qb = 2 * (fx * dx + fy * dy), qc = fx * fx + fy * fy - R * R;
                double disc = qb * qb - 4 * qa * qc;
                if (disc < 0) continue;
                double r = std::sqrt(disc);
                lo = std::max(0.0, (-qb - r) / (2 * qa));
                hi = std::min(1.0, (-qb + r) / (2 * qa));
                if (lo > hi) continue;
            } else if (fx * fx + fy * fy > R * R) {
                continue;
            }
            ++n.touched;
            auto g = [&](double t) {
                ++n.evals;
                double px = a.x + t * dx - x, py = a.y + t * dy - y;
                double d = std::min(R, std::sqrt(px * px + py * py));
                return a.z + t * dz + profile(c, d);
            };
            double best;
            if (hi - lo < 1e-15) {
                best = g(lo);
            } else {
                double x1 = hi - phi * (hi - lo), x2 = lo + phi * (hi - lo), g1 = g(x1), g2 = g(x2);
                for (int k = 0; k < 80 && hi - lo > 1e-14; ++k) {
                    ++n.iters;
                    if (g1 > g2) { lo = x1; x1 = x2; g1 = g2; x2 = lo + phi * (hi - lo); g2 = g(x2); }
                    else         { hi = x2; x2 = x1; g2 = g1; x1 = hi - phi * (hi - lo); g1 = g(x1); }
                }
                best = std::min({g(lo), g(hi), g1, g2});
            }
            double& h = s.at(i, j);
            if (best < h) h = best;
        }
    g_moves.fetch_add(1, std::memory_order_relaxed);
    n.flush();
}

void cut_passes(ZMap& s, const Cutter& c, const std::vector<std::vector<CLPoint>>& passes) {
    check_passes("cut_passes", s, c, passes);
    for (const auto& p : passes)
        for (std::size_t k = 1; k < p.size(); ++k)
            if (p[k - 1].contact && p[k].contact) cut_move(s, c, p[k - 1], p[k]);
}

void cut_passes_threaded(ZMap& s, const Cutter& c, const std::vector<std::vector<CLPoint>>& passes, int threads) {
    if (c.kind == CutterKind::Disc) throw std::invalid_argument("a disc cutter has no rotational profile");
    if (c.kind == CutterKind::Profile && c.segs.empty())
        throw std::invalid_argument("profile cutter has no segments (use profile_cutter)");
    check_passes("cut_passes_threaded", s, c, passes);
    unsigned long long moves = 0;
    for (const auto& p : passes)
        for (std::size_t k = 1; k < p.size(); ++k) moves += (p[k - 1].contact && p[k].contact) ? 1 : 0;
    g_moves.fetch_add(moves, std::memory_order_relaxed);
    if (s.ny <= 0 || s.nx <= 0) return;
    detail::parallel_blocks(static_cast<std::size_t>(s.ny), threads, [&](std::size_t b, std::size_t e, int) {
        Count n;
        for (const auto& p : passes)
            for (std::size_t k = 1; k < p.size(); ++k)
                if (p[k - 1].contact && p[k].contact)
                    cut_rows(s, c, p[k - 1], p[k], static_cast<int>(b), static_cast<int>(e) - 1, n);
        n.flush();
    });
}

ZMapCounters zmap_counters() {
    ZMapCounters z;
    z.moves = g_moves.load(std::memory_order_relaxed);
    z.cells_scanned = g_scanned.load(std::memory_order_relaxed);
    z.cells_touched = g_touched.load(std::memory_order_relaxed);
    z.closed_form_cells = g_closed.load(std::memory_order_relaxed);
    z.g_evals = g_evals.load(std::memory_order_relaxed);
    z.golden_iterations = g_iters.load(std::memory_order_relaxed);
    return z;
}

void reset_zmap_counters() {
    for (auto* a : {&g_moves, &g_scanned, &g_touched, &g_closed, &g_evals, &g_iters}) a->store(0, std::memory_order_relaxed);
}

ZMap target_heights(const TriMesh& mesh, const ZMap& grid) {
    validate_zmap(grid, "target_heights");
    ZMap t = grid;
    std::vector<std::size_t> cand;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (int j = 0; j < grid.ny; ++j)
        for (int i = 0; i < grid.nx; ++i) {
            double x = grid.cx(i), y = grid.cy(j);
            mesh.query(x, y, 0.0, cand);
            double best = -std::numeric_limits<double>::infinity();
            for (std::size_t k : cand) {
                const Tri& tr = mesh.triangles()[k];
                // barycentric in xy
                double d = (tr.b.y - tr.c.y) * (tr.a.x - tr.c.x) + (tr.c.x - tr.b.x) * (tr.a.y - tr.c.y);
                if (std::fabs(d) < 1e-300) continue;
                double l1 = ((tr.b.y - tr.c.y) * (x - tr.c.x) + (tr.c.x - tr.b.x) * (y - tr.c.y)) / d;
                double l2 = ((tr.c.y - tr.a.y) * (x - tr.c.x) + (tr.a.x - tr.c.x) * (y - tr.c.y)) / d;
                double l3 = 1 - l1 - l2;
                const double e = -1e-12;
                if (l1 < e || l2 < e || l3 < e) continue;
                best = std::max(best, l1 * tr.a.z + l2 * tr.b.z + l3 * tr.c.z);
            }
            t.at(i, j) = std::isinf(best) ? nan : best;
        }
    return t;
}

ZStats deviation(const ZMap& s, const ZMap& t, double xmin, double xmax, double ymin, double ymax) {
    validate_zmap(s, "deviation");
    validate_zmap(t, "deviation");
    if (s.nx != t.nx || s.ny != t.ny)
        detail::bad_arg("deviation", "target.nx", t.nx, "the target must have the stock's nx and ny");
    ZStats st{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(), 0, 0};
    double sum = 0;
    for (int j = 0; j < s.ny; ++j)
        for (int i = 0; i < s.nx; ++i) {
            double x = s.cx(i), y = s.cy(j);
            if (x < xmin || x > xmax || y < ymin || y > ymax) continue;
            double tv = t.at(i, j);
            if (std::isnan(tv)) continue;
            double d = s.at(i, j) - tv;
            st.min_dev = std::min(st.min_dev, d);
            st.max_dev = std::max(st.max_dev, d);
            sum += d;
            ++st.cells;
        }
    st.mean_dev = st.cells ? sum / st.cells : 0;
    return st;
}

StockMesh zmap_mesh(const ZMap& s, double zb) {
    validate_zmap(s, "zmap_mesh");
    detail::require_finite("zmap_mesh", "z_bottom", zb);
    if (s.nx < 1 || s.ny < 1) detail::bad_arg("zmap_mesh", "stock.nx", s.nx, "the stock needs nx >= 1 and ny >= 1");
    StockMesh m;
    const int nx = s.nx, ny = s.ny;
    // top vertices (row-major), then bottom vertices along the boundary ring
    m.vertices.reserve(static_cast<std::size_t>(nx) * ny + 2 * (nx + ny));
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) m.vertices.push_back({s.cx(i), s.cy(j), s.at(i, j)});
    auto top = [&](int i, int j) { return j * nx + i; };
    auto tri = [&](int a, int b, int c) {
        m.triangles.push_back(a);
        m.triangles.push_back(b);
        m.triangles.push_back(c);
    };
    for (int j = 0; j + 1 < ny; ++j)
        for (int i = 0; i + 1 < nx; ++i) {
            int a = top(i, j), b = top(i + 1, j), c = top(i + 1, j + 1), d = top(i, j + 1);
            tri(a, b, c);                                 // counter-clockwise seen from above: normal up
            tri(a, c, d);
        }
    // boundary ring of top vertices, counter-clockwise seen from above
    std::vector<int> ring;
    for (int i = 0; i < nx; ++i) ring.push_back(top(i, 0));
    for (int j = 1; j < ny; ++j) ring.push_back(top(nx - 1, j));
    for (int i = nx - 2; i >= 0; --i) ring.push_back(top(i, ny - 1));
    for (int j = ny - 2; j >= 1; --j) ring.push_back(top(0, j));
    int base = static_cast<int>(m.vertices.size());
    for (int v : ring) m.vertices.push_back({m.vertices[v].x, m.vertices[v].y, zb});
    int n = static_cast<int>(ring.size());
    for (int k = 0; k < n; ++k) {                        // walls: outward normals
        int t0 = ring[k], t1 = ring[(k + 1) % n], b0 = base + k, b1 = base + (k + 1) % n;
        tri(t0, b0, b1);
        tri(t0, b1, t1);
    }
    // bottom: fan from a centre vertex, normal down
    P3 c{0.5 * (s.cx(0) + s.cx(nx - 1)), 0.5 * (s.cy(0) + s.cy(ny - 1)), zb};
    int ci = static_cast<int>(m.vertices.size());
    m.vertices.push_back(c);
    for (int k = 0; k < n; ++k) tri(ci, base + (k + 1) % n, base + k);
    return m;
}

namespace {

// Every triangle index names a vertex (a StockMesh is a plain struct; its fields can be set from Python).
void check_indices(const char* fn, const StockMesh& m) {
    if (m.triangles.size() % 3 != 0)
        detail::bad_arg(fn, "mesh.triangles.size()", static_cast<double>(m.triangles.size()), "must be a multiple of 3");
    for (int k : m.triangles)
        if (k < 0 || static_cast<std::size_t>(k) >= m.vertices.size())
            detail::bad_arg(fn, "mesh.triangles[]", k, "must index a vertex");
}

}  // namespace

double mesh_volume(const StockMesh& m) {
    check_indices("mesh_volume", m);
    double v = 0;
    for (std::size_t k = 0; k + 2 < m.triangles.size(); k += 3) {
        const P3 &a = m.vertices[m.triangles[k]], &b = m.vertices[m.triangles[k + 1]], &c = m.vertices[m.triangles[k + 2]];
        v += a.x * (b.y * c.z - b.z * c.y) - a.y * (b.x * c.z - b.z * c.x) + a.z * (b.x * c.y - b.y * c.x);
    }
    return v / 6.0;
}

bool write_stl(const StockMesh& m, const std::string& path) {
    check_indices("write_stl", m);
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    char header[80] = "lithocam stock mesh";
    f.write(header, 80);
    std::uint32_t n = static_cast<std::uint32_t>(m.triangles.size() / 3);
    f.write(reinterpret_cast<const char*>(&n), 4);
    for (std::size_t k = 0; k + 2 < m.triangles.size(); k += 3) {
        const P3 &a = m.vertices[m.triangles[k]], &b = m.vertices[m.triangles[k + 1]], &c = m.vertices[m.triangles[k + 2]];
        double ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z, vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
        double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
        double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        float rec[12] = {static_cast<float>(nl > 0 ? nx / nl : 0), static_cast<float>(nl > 0 ? ny / nl : 0),
                         static_cast<float>(nl > 0 ? nz / nl : 0),
                         static_cast<float>(a.x), static_cast<float>(a.y), static_cast<float>(a.z),
                         static_cast<float>(b.x), static_cast<float>(b.y), static_cast<float>(b.z),
                         static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.z)};
        f.write(reinterpret_cast<const char*>(rec), 48);
        std::uint16_t attr = 0;
        f.write(reinterpret_cast<const char*>(&attr), 2);
    }
    return static_cast<bool>(f);
}

}  // namespace lithocam
