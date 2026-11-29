// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
#include "lithocam/pathdrop.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "parallel.hpp"
#include "validate.hpp"

namespace lithocam {

namespace {

constexpr double NEG = -std::numeric_limits<double>::infinity();

// The square a drop-cutter query must cover: a disc's footprint is a rectangle 2R by w (as drop_cutter).
double query_radius(const Cutter& c) {
    return c.kind == CutterKind::Disc ? std::hypot(c.radius, 0.5 * c.thickness) : c.radius;
}

// The drop-cutter the path code calls: the mesh's own query (serial) or a per-thread scratch (zigzag_threaded).
// Both give the same value bit for bit.
struct SerialDrop {
    double operator()(const Cutter& c, const TriMesh& m, double x, double y) const { return drop_cutter(c, m, x, y); }
    void candidates(const TriMesh& m, double x, double y, double r, std::vector<std::size_t>& out) const {
        m.query(x, y, r, out);
    }
};

struct ScratchDrop {
    QueryScratch sc;
    std::vector<std::size_t> cand;
    double operator()(const Cutter& c, const TriMesh& m, double x, double y) {
        return drop_cutter_scratch(c, m, x, y, sc, cand);
    }
    void candidates(const TriMesh& m, double x, double y, double r, std::vector<std::size_t>& out) {
        m.query_scratch(x, y, r, out, sc);
    }
};

template <class Drop>
CLPoint at(Drop& drop, const Cutter& c, const TriMesh& m, double x, double y, double floor) {
    double z = drop(c, m, x, y);
    if (std::isinf(z)) return {x, y, floor, false};
    return {x, y, z, true};
}

// ---------------------------------------------------------------- gouge certificate of one chord
//
// The drop-cutter height along a chord a-b is z(t) = max over triangles T of z_T(t), z_T = drop_triangle, t in [0, 1].
// Each z_T is concave on the set of t where it is finite (its support), and that set is an interval: z_T is the
// maximum over the points p of T under the cutter of p.z - f(offset of p from the axis), with f convex (every
// profile of dropcutter.hpp, and the disc's circle), so (t, p) -> p.z - f(...) is jointly concave on a convex set
// and its maximum over p is concave in t; the support is the set of t where the cutter's footprint meets T, a convex
// set. With the chord L(t) linear, g_T = z_T - L is concave on the support too.
//
// Per triangle, sample g_T at t = 0, 1/2, 1. Between two neighbouring samples a concave g lies on or below the
// secant through the two samples on its left, extended to the right (line A), and on or below the secant through
// the two samples on its right, extended to the left (line B), wherever g is finite. So max g_T between them is at
// most the maximum of min(A, B) there (or of the one line that exists). Where no line exists (next to the end of the
// support), a cap applies: while the axis moves from P_i to P_i+1 (xy distance delta), every point of T under the
// cutter lies within R + delta of P_i and at least d (the distance from the piece of chord to T) from the axis, so
// z_T <= (highest point of T within R + delta of P_i: a flat drop-cutter of that radius) - f(d) (a disc: disc_cap,
// the same argument in the disc's own frame). The cap tends to z_T(t_i) as the interval shrinks. The triangle is
// proved when every bound is <= tol. Otherwise the interval with the largest bound gets one more sample (where its
// two lines cross, else at its middle), up to kCertSamples samples per triangle. The chord is kept when every triangle in the cutter's reach is proved; a sample above tol, or a
// triangle not proved within the budget, refines the chord. (Triangles and pieces of chord out of the cutter's reach
// are skipped; a triangle in reach with no finite sample gets one at the point of the chord closest to it. A triangle
// whose cap over the whole chord stays within tol of the chord's lower end, or whose plane cap (plane_cap) stays
// within tol of the chord, needs no sample at all.)
constexpr int kCertSamples = 40;

struct Cert {
    std::vector<std::size_t> cand;
    std::vector<double> t, v;   // one triangle's samples, sorted by t
    std::vector<double> cap;    // per interval [t[i], t[i+1]]: the cap (relative to the chord), NaN until computed
};

double dist2_point_seg(double px, double py, double ax, double ay, double bx, double by) {
    const double dx = bx - ax, dy = by - ay, q = dx * dx + dy * dy;
    double t = q > 0 ? ((px - ax) * dx + (py - ay) * dy) / q : 0.0;
    t = std::min(1.0, std::max(0.0, t));
    const double ex = ax + t * dx - px, ey = ay + t * dy - py;
    return ex * ex + ey * ey;
}

double orient(double ax, double ay, double bx, double by, double cx, double cy) {
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
}

// Do the xy segments p-q and r-s cross properly (touching is caught by the point distances)?
bool seg_cross(double px, double py, double qx, double qy, double rx, double ry, double sx, double sy) {
    const double d1 = orient(rx, ry, sx, sy, px, py), d2 = orient(rx, ry, sx, sy, qx, qy);
    const double d3 = orient(px, py, qx, qy, rx, ry), d4 = orient(px, py, qx, qy, sx, sy);
    return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
}

bool in_tri(const Tri& t, double px, double py) {
    const double d1 = orient(t.a.x, t.a.y, t.b.x, t.b.y, px, py), d2 = orient(t.b.x, t.b.y, t.c.x, t.c.y, px, py),
                 d3 = orient(t.c.x, t.c.y, t.a.x, t.a.y, px, py);
    const bool neg = d1 < 0 || d2 < 0 || d3 < 0, pos = d1 > 0 || d2 > 0 || d3 > 0;
    return !(neg && pos);
}

// xy distance from the point (px, py) to the triangle's xy projection (its three edges when degenerate).
double point_tri_dist(const Tri& t, double px, double py) {
    if (in_tri(t, px, py)) return 0.0;
    return std::sqrt(std::min({dist2_point_seg(px, py, t.a.x, t.a.y, t.b.x, t.b.y),
                               dist2_point_seg(px, py, t.b.x, t.b.y, t.c.x, t.c.y),
                               dist2_point_seg(px, py, t.c.x, t.c.y, t.a.x, t.a.y)}));
}

// xy distance between the segment a-b and the triangle.
double seg_tri_dist(const Tri& t, double ax, double ay, double bx, double by) {
    if (in_tri(t, ax, ay) || in_tri(t, bx, by)) return 0.0;
    const P3* v[3] = {&t.a, &t.b, &t.c};
    double d2 = std::numeric_limits<double>::infinity();
    for (int e = 0; e < 3; ++e) {
        const P3 &p = *v[e], &q = *v[(e + 1) % 3];
        if (seg_cross(ax, ay, bx, by, p.x, p.y, q.x, q.y)) return 0.0;
        d2 = std::min({d2, dist2_point_seg(p.x, p.y, ax, ay, bx, by), dist2_point_seg(ax, ay, p.x, p.y, q.x, q.y),
                       dist2_point_seg(bx, by, p.x, p.y, q.x, q.y)});
    }
    return std::sqrt(d2);
}

// max over u in [0, 1] of min(A0 + u (A1 - A0), B0 + u (B1 - B0)); *at receives where it is attained.
double max_min_lines(double A0, double A1, double B0, double B1, double* at) {
    const double e0 = A0 - B0, e1 = A1 - B1;
    if ((e0 >= 0) == (e1 >= 0)) {
        const double lo = e0 >= 0 ? B0 : A0, hi = e0 >= 0 ? B1 : A1;
        *at = hi >= lo ? 1.0 : 0.0;
        return std::max(lo, hi);
    }
    const double u = e0 / (e0 - e1);
    *at = u;
    return A0 + u * (A1 - A0);
}

// Bound of the concave g on [t[i], t[i+1]] from the samples (see above); cap_rel(i) is the cap's bound there.
// *at receives the fraction of the interval where two lines meet when that is inside it (the next sample goes
// there), else 0.5.
template <class Cap>
double interval_bound(const std::vector<double>& t, const std::vector<double>& v, std::size_t i, bool any, Cap cap_rel,
                      double* at) {
    const std::size_t n = t.size();
    *at = 0.5;
    const bool f0 = std::isfinite(v[i]), f1 = std::isfinite(v[i + 1]);
    if (any && !f0 && !f1) return NEG;                    // the support (an interval holding a finite sample) misses it
    const double w = t[i + 1] - t[i];
    const bool hasA = f0 && i >= 1 && std::isfinite(v[i - 1]);
    const bool hasB = f1 && i + 2 < n && std::isfinite(v[i + 2]);
    double A1 = 0, B0 = 0;
    if (hasA) A1 = v[i] + (v[i] - v[i - 1]) / (t[i] - t[i - 1]) * w;
    if (hasB) B0 = v[i + 1] - (v[i + 2] - v[i + 1]) / (t[i + 2] - t[i + 1]) * w;
    if (hasA && hasB) {
        double u;
        const double s = max_min_lines(v[i], A1, B0, v[i + 1], &u);
        if (u > 0.05 && u < 0.95) *at = u;
        return s;
    }
    if (hasA) return std::max(v[i], A1);
    if (hasB) return std::max(B0, v[i + 1]);
    return cap_rel(i);
}

// Cap of a disc cutter while its axis moves from (x0, y0) to (x1, y1): in the disc frame (u along the heading, l
// across), every point of T under the disc lies in the box swept by the footprint (|u| <= R, |l| <= w / 2), and its
// u lies at least g from the axis, g the gap between the u-ranges of T's part in the box and of the axis; so
// z_T <= (highest point of T in the box) - f(g), f(u) = R - sqrt(R^2 - u^2). NEG when T misses the box.
double disc_cap(const Cutter& c, const Tri& T, double x0, double y0, double x1, double y1) {
    const double R = c.radius, hw = 0.5 * c.thickness, cu = std::cos(c.heading), su = std::sin(c.heading);
    struct V3 {
        double u, l, z;
    };
    auto to = [&](const P3& q) {
        const double dx = q.x - x0, dy = q.y - y0;
        return V3{dx * cu + dy * su, -dx * su + dy * cu, q.z};
    };
    const double du = (x1 - x0) * cu + (y1 - y0) * su, dl = -(x1 - x0) * su + (y1 - y0) * cu;
    const double ua = std::min(0.0, du), ub = std::max(0.0, du);
    // clip the triangle by the four sides of the box (Sutherland-Hodgman, z interpolated along the edges)
    V3 a[16] = {to(T.a), to(T.b), to(T.c)}, b[16];
    int n = 3;
    const double lim[4] = {ub + R, -(ua - R), std::max(0.0, dl) + hw, -(std::min(0.0, dl) - hw)};
    for (int side = 0; side < 4 && n > 0; ++side) {
        auto val = [&](const V3& q) { return (side < 2 ? q.u : q.l) * (side % 2 == 0 ? 1.0 : -1.0) - lim[side]; };
        int m = 0;
        for (int i = 0; i < n; ++i) {
            const V3 &P = a[i], &Q = a[(i + 1) % n];
            const double fp = val(P), fq = val(Q);
            if (fp <= 0) b[m++] = P;
            if ((fp < 0 && fq > 0) || (fp > 0 && fq < 0)) {
                const double t = fp / (fp - fq);
                b[m++] = {P.u + t * (Q.u - P.u), P.l + t * (Q.l - P.l), P.z + t * (Q.z - P.z)};
            }
        }
        n = m;
        for (int i = 0; i < n; ++i) a[i] = b[i];
    }
    if (n == 0) return NEG;
    double zmax = NEG, umin = std::numeric_limits<double>::infinity(), umax = -umin;
    for (int i = 0; i < n; ++i) {
        zmax = std::max(zmax, a[i].z);
        umin = std::min(umin, a[i].u);
        umax = std::max(umax, a[i].u);
    }
    const double g = std::min(R, std::max({0.0, umin - ub, ua - umax}));
    return zmax - (R - std::sqrt(std::max(0.0, R * R - g * g)));
}

// Is max over the chord of (z_T - L) <= tol proved for this triangle? False on a sample above tol or when the budget
// of samples runs out first.
bool prove_triangle(const Cutter& c, const Tri& T, const CLPoint& a, const CLPoint& b, double tol, Cert& w) {
    const double Rq = query_radius(c);
    auto px = [&](double s) { return s == 0 ? a.x : s == 1 ? b.x : (1 - s) * a.x + s * b.x; };
    auto py = [&](double s) { return s == 0 ? a.y : s == 1 ? b.y : (1 - s) * a.y + s * b.y; };
    auto chord = [&](double s) { return (1 - s) * a.z + s * b.z; };
    auto g = [&](double s) { return drop_triangle(c, T, px(s), py(s)) - chord(s); };
    auto& t = w.t;
    auto& v = w.v;
    auto& capc = w.cap;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    t.assign({0.0, 0.5, 1.0});
    v.resize(t.size());
    bool any = false;
    for (std::size_t k = 0; k < t.size(); ++k) {
        v[k] = g(t[k]);
        if (v[k] > tol) return false;
        any = any || std::isfinite(v[k]);
    }
    if (!any) {                     // in reach but between the samples: sample the chord's point closest to T
        double lo = 0, hi = 1;
        for (int k = 0; k < 60; ++k) {    // golden section on the convex distance along the chord
            const double m1 = lo + 0.381966011250105 * (hi - lo), m2 = hi - 0.381966011250105 * (hi - lo);
            if (point_tri_dist(T, px(m1), py(m1)) <= point_tri_dist(T, px(m2), py(m2))) hi = m2; else lo = m1;
        }
        const double s = 0.5 * (lo + hi), gs = g(s);
        if (gs > tol) return false;
        if (std::isfinite(gs)) {
            const auto it = std::upper_bound(t.begin(), t.end(), s);
            v.insert(v.begin() + (it - t.begin()), gs);
            t.insert(it, s);
            any = true;
        }
    }
    capc.assign(t.size() - 1, nan);
    auto cap_rel = [&](std::size_t i) {
        if (std::isnan(capc[i])) {
            const double x0 = px(t[i]), y0 = py(t[i]), x1 = px(t[i + 1]), y1 = py(t[i + 1]);
            const double d = seg_tri_dist(T, x0, y0, x1, y1);
            if (c.kind == CutterKind::Disc) {
                capc[i] = disc_cap(c, T, x0, y0, x1, y1) - std::min(chord(t[i]), chord(t[i + 1]));
            } else if (d > Rq * (1 + 1e-12) + 1e-12) {
                capc[i] = NEG;                                        // this piece of chord is out of reach
            } else {
                const Cutter wide{CutterKind::Flat, Rq + std::hypot(x1 - x0, y1 - y0), 0.0, 0.0, {}};
                const double z = drop_triangle(wide, T, x0, y0) - profile(c, std::min(d, c.radius));
                capc[i] = z - std::min(chord(t[i]), chord(t[i + 1]));
            }
        }
        return capc[i];
    };
    while (true) {
        double worst = NEG, wat = 0.5;
        std::size_t wi = 0;
        for (std::size_t i = 0; i + 1 < t.size(); ++i) {
            double at;
            const double s = interval_bound(t, v, i, any, cap_rel, &at);
            if (s > worst) { worst = s; wi = i; wat = at; }
        }
        if (worst <= tol) return true;
        if (static_cast<int>(t.size()) >= kCertSamples || t[wi + 1] - t[wi] < 1e-12) return false;
        const double s = t[wi] + wat * (t[wi + 1] - t[wi]), gs = g(s);
        if (gs > tol) return false;
        t.insert(t.begin() + static_cast<std::ptrdiff_t>(wi) + 1, s);
        v.insert(v.begin() + static_cast<std::ptrdiff_t>(wi) + 1, gs);
        capc[wi] = nan;
        capc.insert(capc.begin() + static_cast<std::ptrdiff_t>(wi) + 1, nan);
        any = any || std::isfinite(gs);
    }
}

// Plane cap: T lies in its plane, so z_T is at most the drop-cutter height on the whole (infinite) plane, which is
// plane(P) + c with a constant c = max over offsets u under the cutter of (grad . u - f(|u|)): linear along the
// chord. With s the plane's slope, c is R (sqrt(1 + s^2) - 1) for a ball, s R for a flat, s (R - r) + r (sqrt(1 + s^2)
// - 1) for a bull of corner r, max(0, s - cot a) R for a cone; a profile or a disc takes s times its reach (f >= 0).
// Returns false for a vertical triangle (no plane cap).
bool plane_cap(const Cutter& c, const Tri& T, double& z0x, double& gx, double& gy, double& off) {
    const double ux = T.b.x - T.a.x, uy = T.b.y - T.a.y, uz = T.b.z - T.a.z;
    const double vx = T.c.x - T.a.x, vy = T.c.y - T.a.y, vz = T.c.z - T.a.z;
    const double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const double nl = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (!(std::fabs(nz) > 1e-9 * nl)) return false;
    gx = -nx / nz;
    gy = -ny / nz;
    z0x = T.a.z - gx * T.a.x - gy * T.a.y;          // plane: z = z0x + gx x + gy y
    const double sl = std::hypot(gx, gy), R = c.radius;
    switch (c.kind) {
        case CutterKind::Ball: off = R * (std::sqrt(1 + sl * sl) - 1); break;
        case CutterKind::Flat: off = sl * R; break;
        case CutterKind::Bull: off = sl * (R - c.corner) + c.corner * (std::sqrt(1 + sl * sl) - 1); break;
        case CutterKind::Cone: off = std::max(0.0, sl - 1.0 / std::tan(c.half_angle)) * R; break;
        default: off = sl * query_radius(c); break;
    }
    return true;
}

// Is (drop-cutter height - chord height) <= tol proved over the whole chord a-b? See above.
template <class Drop>
bool gouge_ok(Drop& drop, const Cutter& c, const TriMesh& m, const CLPoint& a, const CLPoint& b, double tol,
              Cert& w) {
    const double R = query_radius(c);
    drop.candidates(m, 0.5 * (a.x + b.x), 0.5 * (a.y + b.y),
                    0.5 * std::max(std::fabs(b.x - a.x), std::fabs(b.y - a.y)) + R, w.cand);
    const double lowL = std::min(a.z, b.z);
    const double bx0 = std::min(a.x, b.x) - R, bx1 = std::max(a.x, b.x) + R;
    const double by0 = std::min(a.y, b.y) - R, by1 = std::max(a.y, b.y) + R;
    for (std::size_t idx : w.cand) {
        const Tri& T = m.triangles()[idx];
        // the cheap caps first, then the distance: z_T <= highest vertex (f >= 0)
        const double zmax = std::max({T.a.z, T.b.z, T.c.z});
        if (zmax - lowL <= tol) continue;
        if (std::max({T.a.x, T.b.x, T.c.x}) < bx0 || std::min({T.a.x, T.b.x, T.c.x}) > bx1 ||
            std::max({T.a.y, T.b.y, T.c.y}) < by0 || std::min({T.a.y, T.b.y, T.c.y}) > by1)
            continue;                                                   // out of reach (bounding boxes)
        // the plane cap, linear along the chord: checked at its two ends
        double z0x, gx, gy, off;
        if (plane_cap(c, T, z0x, gx, gy, off) && z0x + gx * a.x + gy * a.y + off - a.z <= tol &&
            z0x + gx * b.x + gy * b.y + off - b.z <= tol)
            continue;
        const double d = seg_tri_dist(T, a.x, a.y, b.x, b.y);
        if (d > R * (1 + 1e-12) + 1e-12) continue;                     // out of reach of the whole chord
        // the whole-chord cap: highest vertex - f(d) (a disc: disc_cap)
        const double cap = c.kind == CutterKind::Disc ? disc_cap(c, T, a.x, a.y, b.x, b.y)
                                                      : zmax - profile(c, std::min(d, c.radius));
        if (cap - lowL <= tol) continue;
        if (!prove_triangle(c, T, a, b, tol, w)) return false;
    }
    return true;
}

template <class Drop>
void refine(Drop& drop, const Cutter& c, const TriMesh& m, const CLPoint& a, const CLPoint& b, const PathParams& p,
            int depth, std::vector<CLPoint>& out, Cert& w) {
    double len = std::hypot(b.x - a.x, b.y - a.y);
    // hard floor: min_step / 1000. Where the cutter first meets a sharp edge the CL height rises like a square
    // root, and a chord over even min_step can sag well below it (a gouge of about 0.1 mm at 0.02 mm for a 3 mm
    // ball), so deviation keeps refining below min_step; a contact change alone stops at min_step. At a jump of
    // the CL height (a flat cutter passing a vertical wall) no chord meets the tolerance: the floor then leaves one
    // kept point on each side of the jump, at most min_step / 1000 apart.
    if (len <= p.min_step * 1e-3 || depth > 60) {
        out.push_back(b);
        return;
    }
    CLPoint mid = at(drop, c, m, 0.5 * (a.x + b.x), 0.5 * (a.y + b.y), p.floor);
    // also probe the quarter points, so a narrow feature between a and mid or mid and b is not missed when the
    // midpoint happens to lie on the chord
    CLPoint q1 = at(drop, c, m, 0.75 * a.x + 0.25 * b.x, 0.75 * a.y + 0.25 * b.y, p.floor);
    CLPoint q3 = at(drop, c, m, 0.25 * a.x + 0.75 * b.x, 0.25 * a.y + 0.75 * b.y, p.floor);
    double dev = std::max({std::fabs(mid.z - 0.5 * (a.z + b.z)), std::fabs(q1.z - (0.75 * a.z + 0.25 * b.z)),
                           std::fabs(q3.z - (0.25 * a.z + 0.75 * b.z))});
    bool contact_change = a.contact != b.contact || a.contact != mid.contact || a.contact != q1.contact ||
                          a.contact != q3.contact;
    bool keep;
    if (contact_change)
        keep = len <= p.min_step;
    else
        // the probes first (cheap); then the certificate: the CL surface never rises more than tol above the chord
        keep = dev <= p.tol && gouge_ok(drop, c, m, a, b, p.tol, w);
    if (keep) {
        out.push_back(b);
        return;
    }
    refine(drop, c, m, a, mid, p, depth + 1, out, w);
    refine(drop, c, m, mid, b, p, depth + 1, out, w);
}

void check_params(const char* fn, const PathParams& p) {
    detail::require_positive(fn, "p.max_step", p.max_step);
    detail::require_positive(fn, "p.min_step", p.min_step);
    detail::require_positive(fn, "p.tol", p.tol);
    detail::require_finite(fn, "p.floor", p.floor);
}

// First-pass sample count of a line, checked against kPathMaxSamples before any conversion to int.
int first_pass(const char* fn, double len, const PathParams& p) {
    if (!std::isfinite(len)) detail::bad_arg(fn, "line length", len, "must be finite");
    const double n = std::ceil(len / p.max_step);
    if (!(n <= static_cast<double>(kPathMaxSamples)))
        detail::bad_arg(fn, "p.max_step", p.max_step, "gives more than 2^30 first-pass samples (kPathMaxSamples)");
    return std::max(1, static_cast<int>(n));
}

template <class Drop>
std::vector<CLPoint> line(Drop& drop, const Cutter& cutter, const TriMesh& mesh, double x0, double y0, double x1,
                          double y1, const PathParams& p, int n) {
    std::vector<CLPoint> out;
    Cert w;
    CLPoint prev = at(drop, cutter, mesh, x0, y0, p.floor);
    out.push_back(prev);
    for (int i = 1; i <= n; ++i) {
        double t = static_cast<double>(i) / n;
        CLPoint cur = at(drop, cutter, mesh, x0 + t * (x1 - x0), y0 + t * (y1 - y0), p.floor);
        refine(drop, cutter, mesh, prev, cur, p, 0, out, w);
        prev = cur;
    }
    return out;
}

// Pass count of the zig-zag, checked against kPathMaxSamples before any conversion to int.
int zig_count(const char* fn, double ymin, double ymax, double stepover) {
    const double n = std::ceil((ymax - ymin) / stepover);
    if (!(n < static_cast<double>(kPathMaxSamples)))
        detail::bad_arg(fn, "stepover", stepover, "gives more than 2^30 passes (kPathMaxSamples)");
    return std::max(1, static_cast<int>(n));
}

void check_zigzag(const char* fn, const Cutter& cutter, double xmin, double xmax, double ymin, double ymax,
                  double stepover, const PathParams& p) {
    detail::require_cutter(fn, cutter);
    detail::require_range(fn, "xmin", xmin, "xmax", xmax);
    detail::require_range(fn, "ymin", ymin, "ymax", ymax);
    detail::require_positive(fn, "stepover", stepover);
    check_params(fn, p);
}

// Pass i of the zig-zag (lines along x, alternating direction); n first-pass samples per line.
template <class Drop>
std::vector<CLPoint> zig_pass(Drop& drop, const Cutter& cutter, const TriMesh& mesh, double xmin, double xmax,
                              double ymin, double ymax, double stepover, const PathParams& p, int i, int n) {
    double y = std::min(ymax, ymin + i * stepover);
    if (i % 2 == 0) return line(drop, cutter, mesh, xmin, y, xmax, y, p, n);
    return line(drop, cutter, mesh, xmax, y, xmin, y, p, n);
}

}  // namespace

std::vector<CLPoint> adaptive_line(const Cutter& cutter, const TriMesh& mesh, double x0, double y0, double x1,
                                   double y1, const PathParams& p) {
    constexpr const char* fn = "adaptive_line";
    detail::require_cutter(fn, cutter);
    detail::require_finite(fn, "x0", x0);
    detail::require_finite(fn, "y0", y0);
    detail::require_finite(fn, "x1", x1);
    detail::require_finite(fn, "y1", y1);
    check_params(fn, p);
    const int n = first_pass(fn, std::hypot(x1 - x0, y1 - y0), p);
    SerialDrop drop;
    return line(drop, cutter, mesh, x0, y0, x1, y1, p, n);
}

std::vector<std::vector<CLPoint>> zigzag(const Cutter& cutter, const TriMesh& mesh, double xmin, double xmax,
                                         double ymin, double ymax, double stepover, const PathParams& p) {
    check_zigzag("zigzag", cutter, xmin, xmax, ymin, ymax, stepover, p);
    const int n = zig_count("zigzag", ymin, ymax, stepover), ns = first_pass("zigzag", xmax - xmin, p);
    std::vector<std::vector<CLPoint>> passes;
    SerialDrop drop;
    for (int i = 0; i <= n; ++i)
        passes.push_back(zig_pass(drop, cutter, mesh, xmin, xmax, ymin, ymax, stepover, p, i, ns));
    return passes;
}

std::vector<std::vector<CLPoint>> zigzag_threaded(const Cutter& cutter, const TriMesh& mesh, double xmin, double xmax,
                                                  double ymin, double ymax, double stepover, const PathParams& p,
                                                  int threads) {
    if (cutter.kind == CutterKind::Profile && cutter.segs.empty())
        throw std::invalid_argument("profile cutter has no segments (use profile_cutter)");
    check_zigzag("zigzag_threaded", cutter, xmin, xmax, ymin, ymax, stepover, p);
    const int n = zig_count("zigzag_threaded", ymin, ymax, stepover);
    const int ns = first_pass("zigzag_threaded", xmax - xmin, p);
    std::vector<std::vector<CLPoint>> passes(static_cast<std::size_t>(n) + 1);
    detail::parallel_blocks(passes.size(), threads, [&](std::size_t b, std::size_t e, int) {
        ScratchDrop drop;
        for (std::size_t i = b; i < e; ++i)
            passes[i] = zig_pass(drop, cutter, mesh, xmin, xmax, ymin, ymax, stepover, p, static_cast<int>(i), ns);
    });
    return passes;
}

}  // namespace lithocam
