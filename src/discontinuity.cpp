// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
// Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
// Source: native/discontinuity_worker/frahan_discontinuity_worker.cpp (clean-room: from the cited papers, no
// CloudCompare / qFACETS code). Changes: library API instead of a PLY/JSON process, no OpenMP pragmas, index-stable
// CSR grid (the cloud is not reordered), dip direction fixed (atan2(-px, -py) of the downward pole).
#include "lithocam/discontinuity.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace lithocam {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kD2R = kPi / 180.0;

inline double dot(const P3& a, const P3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double d2(const P3& a, const P3& b) {
    const double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}
inline double axial_deg(const P3& a, const P3& b) { return std::acos(std::min(1.0, std::fabs(dot(a, b)))) / kD2R; }

// Smallest eigenpair of the symmetric 3x3 [[a,d,e],[d,b,f],[e,f,c]] (closed form, Smith 1961), and the trace.
void eig_smallest(double a, double b, double c, double d, double e, double f, double& l0, double n[3], double& tr) {
    const double p1 = d * d + e * e + f * f;
    tr = a + b + c;
    if (p1 < 1e-30) {
        const double ev[3] = {a, b, c};
        int mi = 0;
        if (ev[1] < ev[mi]) mi = 1;
        if (ev[2] < ev[mi]) mi = 2;
        l0 = ev[mi];
        n[0] = mi == 0; n[1] = mi == 1; n[2] = mi == 2;
        return;
    }
    const double q = tr / 3.0;
    const double p2 = (a - q) * (a - q) + (b - q) * (b - q) + (c - q) * (c - q) + 2 * p1;
    const double p = std::sqrt(p2 / 6.0);
    const double Ba = (a - q) / p, Bb = (b - q) / p, Bc = (c - q) / p, Bd = d / p, Be = e / p, Bf = f / p;
    const double detB = Ba * (Bb * Bc - Bf * Bf) - Bd * (Bd * Bc - Bf * Be) + Be * (Bd * Bf - Bb * Be);
    const double r = std::clamp(detB / 2.0, -1.0, 1.0);
    const double phi = std::acos(r) / 3.0;
    l0 = q + 2 * p * std::cos(phi + 2.0 * kPi / 3.0);
    const double r0[3] = {a - l0, d, e}, r1[3] = {d, b - l0, f}, r2[3] = {e, f, c - l0};
    auto cross = [](const double* u, const double* v, double* o) {
        o[0] = u[1] * v[2] - u[2] * v[1];
        o[1] = u[2] * v[0] - u[0] * v[2];
        o[2] = u[0] * v[1] - u[1] * v[0];
    };
    double c01[3], c02[3], c12[3];
    cross(r0, r1, c01);
    cross(r0, r2, c02);
    cross(r1, r2, c12);
    const double n01 = c01[0] * c01[0] + c01[1] * c01[1] + c01[2] * c01[2];
    const double n02 = c02[0] * c02[0] + c02[1] * c02[1] + c02[2] * c02[2];
    const double n12 = c12[0] * c12[0] + c12[1] * c12[1] + c12[2] * c12[2];
    const double* best = c01;
    double bn = n01;
    if (n02 > bn) { best = c02; bn = n02; }
    if (n12 > bn) { best = c12; bn = n12; }
    if (bn < 1e-30) { n[0] = 0; n[1] = 0; n[2] = 1; return; }
    const double inv = 1.0 / std::sqrt(bn);
    n[0] = best[0] * inv; n[1] = best[1] * inv; n[2] = best[2] * inv;
}

// Counting-sort CSR uniform grid (Hoetzlein 2014). Holds a permutation instead of reordering the caller's points.
struct CsrGrid {
    const std::vector<P3>& P;
    double cell, minx, miny, minz;
    int nx, ny, nz;
    std::vector<int> start, order;
    CsrGrid(const std::vector<P3>& pts, double want, long long max_cells = 200000000LL) : P(pts) {
        double maxx = -1e300, maxy = -1e300, maxz = -1e300;
        minx = miny = minz = 1e300;
        for (const P3& q : P) {
            minx = std::min(minx, q.x); miny = std::min(miny, q.y); minz = std::min(minz, q.z);
            maxx = std::max(maxx, q.x); maxy = std::max(maxy, q.y); maxz = std::max(maxz, q.z);
        }
        cell = std::max(want, 1e-9);
        for (;;) {
            nx = std::max(1, static_cast<int>((maxx - minx) / cell) + 1);
            ny = std::max(1, static_cast<int>((maxy - miny) / cell) + 1);
            nz = std::max(1, static_cast<int>((maxz - minz) / cell) + 1);
            if (static_cast<double>(nx) * ny * nz <= static_cast<double>(max_cells)) break;
            cell *= 1.26;
        }
        const long long nc = static_cast<long long>(nx) * ny * nz;
        start.assign(static_cast<size_t>(nc + 1), 0);
        std::vector<long long> ci(P.size());
        for (size_t i = 0; i < P.size(); ++i) {
            ci[i] = cell_of(P[i]);
            ++start[static_cast<size_t>(ci[i] + 1)];
        }
        for (long long c = 0; c < nc; ++c) start[static_cast<size_t>(c + 1)] += start[static_cast<size_t>(c)];
        std::vector<int> cur(start.begin(), start.end() - 1);
        order.resize(P.size());
        for (size_t i = 0; i < P.size(); ++i) order[static_cast<size_t>(cur[static_cast<size_t>(ci[i])]++)] =
            static_cast<int>(i);
    }
    void clampc(int& cx, int& cy, int& cz) const {
        cx = std::clamp(cx, 0, nx - 1); cy = std::clamp(cy, 0, ny - 1); cz = std::clamp(cz, 0, nz - 1);
    }
    long long cell_of(const P3& p) const {
        int cx = static_cast<int>((p.x - minx) / cell), cy = static_cast<int>((p.y - miny) / cell),
            cz = static_cast<int>((p.z - minz) / cell);
        clampc(cx, cy, cz);
        return (static_cast<long long>(cx) * ny + cy) * nz + cz;
    }
    void knn(int s, int K, std::vector<int>& out) const {
        const P3& q = P[static_cast<size_t>(s)];
        int cx = static_cast<int>((q.x - minx) / cell), cy = static_cast<int>((q.y - miny) / cell),
            cz = static_cast<int>((q.z - minz) / cell);
        clampc(cx, cy, cz);
        std::vector<double> bd(static_cast<size_t>(K), 1e300);
        std::vector<int> bi(static_cast<size_t>(K), -1);
        int found = 0;
        const int max_ring = std::max(nx, std::max(ny, nz));
        for (int ring = 0; ring <= max_ring; ++ring) {
            for (int ax = std::max(0, cx - ring); ax <= std::min(nx - 1, cx + ring); ++ax)
                for (int ay = std::max(0, cy - ring); ay <= std::min(ny - 1, cy + ring); ++ay)
                    for (int az = std::max(0, cz - ring); az <= std::min(nz - 1, cz + ring); ++az) {
                        if (std::max(std::abs(ax - cx), std::max(std::abs(ay - cy), std::abs(az - cz))) != ring)
                            continue;
                        const long long cc = (static_cast<long long>(ax) * ny + ay) * nz + az;
                        for (int t = start[static_cast<size_t>(cc)]; t < start[static_cast<size_t>(cc + 1)]; ++t) {
                            const int j = order[static_cast<size_t>(t)];
                            if (j == s) continue;
                            const double d = d2(q, P[static_cast<size_t>(j)]);
                            if (d < bd[static_cast<size_t>(K - 1)] ||
                                (d == bd[static_cast<size_t>(K - 1)] && j < bi[static_cast<size_t>(K - 1)])) {
                                int pos = K - 1;
                                while (pos > 0 && (bd[static_cast<size_t>(pos - 1)] > d ||
                                                   (bd[static_cast<size_t>(pos - 1)] == d &&
                                                    bi[static_cast<size_t>(pos - 1)] > j))) {
                                    bd[static_cast<size_t>(pos)] = bd[static_cast<size_t>(pos - 1)];
                                    bi[static_cast<size_t>(pos)] = bi[static_cast<size_t>(pos - 1)];
                                    --pos;
                                }
                                bd[static_cast<size_t>(pos)] = d;
                                bi[static_cast<size_t>(pos)] = j;
                                if (found < K) ++found;
                            }
                        }
                    }
            const double rmin = static_cast<double>(ring) * cell;
            if (found >= K && rmin * rmin >= bd[static_cast<size_t>(K - 1)]) break;
        }
        out.clear();
        for (int i = 0; i < K && bi[static_cast<size_t>(i)] >= 0; ++i) out.push_back(bi[static_cast<size_t>(i)]);
    }
};

void pca(const std::vector<P3>& P, const std::vector<int>& idx, P3& nrm, double& eta, P3& ctr) {
    const double m = static_cast<double>(idx.size());
    double cx = 0, cy = 0, cz = 0;
    for (int i : idx) { cx += P[static_cast<size_t>(i)].x; cy += P[static_cast<size_t>(i)].y; cz += P[static_cast<size_t>(i)].z; }
    cx /= m; cy /= m; cz /= m;
    double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
    for (int i : idx) {
        const double ax = P[static_cast<size_t>(i)].x - cx, ay = P[static_cast<size_t>(i)].y - cy,
                     az = P[static_cast<size_t>(i)].z - cz;
        xx += ax * ax; xy += ax * ay; xz += ax * az; yy += ay * ay; yz += ay * az; zz += az * az;
    }
    double l0, nv[3], tr;
    eig_smallest(xx, yy, zz, xy, xz, yz, l0, nv, tr);
    nrm = lower_hemisphere({nv[0], nv[1], nv[2]});
    eta = tr > 1e-20 ? l0 / tr : 0.0;
    ctr = {cx, cy, cz};
}

}  // namespace

P3 lower_hemisphere(P3 n) {
    const double L = std::sqrt(dot(n, n));
    if (L < 1e-20) return {0, 0, -1};
    n.x /= L; n.y /= L; n.z /= L;
    if (n.z > 1e-12 || (std::fabs(n.z) <= 1e-12 && (n.x < -1e-12 || (std::fabs(n.x) <= 1e-12 && n.y < 0))))
        return {-n.x, -n.y, -n.z};
    return n;
}

void dip_dipdir(P3 nn, double& dip, double& dd) {
    const P3 n = lower_hemisphere(nn);
    dip = std::acos(std::min(1.0, std::fabs(n.z))) / kD2R;
    if (std::fabs(n.x) < 1e-12 && std::fabs(n.y) < 1e-12) { dd = 0.0; return; }
    // THE FIX: the dip direction is the azimuth of the UPWARD normal's horizontal part (= the steepest descent in
    // plan), i.e. of -pole. Frahan used atan2(n.x, n.y) here: the pole trend, 180 deg off.
    dd = std::fmod(std::atan2(-n.x, -n.y) / kD2R + 360.0, 360.0);
    if (dd >= 360.0 - 1e-9) dd = 0.0;
}

P3 pole_from_dip_dipdir(double dip_deg, double dipdir_deg) {
    const double d = dip_deg * kD2R, a = dipdir_deg * kD2R, s = std::sin(d);
    return lower_hemisphere({-s * std::sin(a), -s * std::cos(a), -std::cos(d)});
}

void knn_grid(const std::vector<P3>& P, int K, std::vector<int>& knn, double& spacing) {
    const int N = static_cast<int>(P.size());
    double maxx = -1e300, maxy = -1e300, maxz = -1e300, mnx = 1e300, mny = 1e300, mnz = 1e300;
    for (const P3& q : P) {
        mnx = std::min(mnx, q.x); mny = std::min(mny, q.y); mnz = std::min(mnz, q.z);
        maxx = std::max(maxx, q.x); maxy = std::max(maxy, q.y); maxz = std::max(maxz, q.z);
    }
    const double bbd = std::sqrt((maxx - mnx) * (maxx - mnx) + (maxy - mny) * (maxy - mny) + (maxz - mnz) * (maxz - mnz));
    const double coarse = std::max(1e-6, bbd / std::cbrt(static_cast<double>(N)));
    spacing = coarse;
    {
        CsrGrid g0(P, coarse);
        std::vector<double> sd;
        std::vector<int> nb;
        for (int i = 0; i < N; i += std::max(1, N / 800)) {
            g0.knn(i, 1, nb);
            if (!nb.empty()) sd.push_back(std::sqrt(d2(P[static_cast<size_t>(i)], P[static_cast<size_t>(nb[0])])));
        }
        std::sort(sd.begin(), sd.end());
        spacing = sd.empty() ? coarse : std::max(1e-9, sd[sd.size() / 2]);
    }
    const double cell_mul = std::min(16.0, std::max(4.0, std::sqrt(6.0 * K)));
    CsrGrid grid(P, std::max(1e-6, cell_mul * spacing), 300000000LL);
    knn.assign(static_cast<size_t>(N) * static_cast<size_t>(K), -1);
    std::vector<int> nb;
    for (int i = 0; i < N; ++i) {
        grid.knn(i, K, nb);
        for (size_t t = 0; t < nb.size() && t < static_cast<size_t>(K); ++t)
            knn[static_cast<size_t>(i) * static_cast<size_t>(K) + t] = nb[t];
    }
}

JointResult joint_sets(const std::vector<P3>& P, const JointOptions& o) {
    const int N = static_cast<int>(P.size()), K = o.k;
    if (K < 3 || N < K + 1) throw std::invalid_argument("joint_sets needs k >= 3 and more than k points");
    JointResult R;
    std::vector<int> knn;
    knn_grid(P, K, knn, R.point_spacing);
    R.normals.resize(static_cast<size_t>(N));
    R.eta.resize(static_cast<size_t>(N));
    std::vector<int> nb;
    for (int i = 0; i < N; ++i) {
        nb.clear();
        for (int t = 0; t < K; ++t) {
            const int x = knn[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(t)];
            if (x >= 0) nb.push_back(x);
        }
        nb.push_back(i);
        P3 c;
        pca(P, nb, R.normals[static_cast<size_t>(i)], R.eta[static_cast<size_t>(i)], c);
    }
    // region growing from the most planar seeds (eta, then index: a total order)
    const double cos_max = std::cos(o.angle_deg * kD2R), band = o.band_factor * R.point_spacing;
    std::vector<int> ord(static_cast<size_t>(N));
    std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        return R.eta[static_cast<size_t>(a)] != R.eta[static_cast<size_t>(b)]
                   ? R.eta[static_cast<size_t>(a)] < R.eta[static_cast<size_t>(b)] : a < b;
    });
    std::vector<char> vis(static_cast<size_t>(N), 0);
    std::vector<int> q;
    for (int seed : ord) {
        if (vis[static_cast<size_t>(seed)] || R.eta[static_cast<size_t>(seed)] > o.seed_eta) continue;
        std::vector<int> mem;
        P3 fn = R.normals[static_cast<size_t>(seed)], fc = P[static_cast<size_t>(seed)];
        const P3 ref = P[static_cast<size_t>(seed)];
        double Sx = 0, Sy = 0, Sz = 0, Sxx = 0, Syy = 0, Szz = 0, Sxy = 0, Sxz = 0, Syz = 0;
        long mc = 0;
        auto refit = [&]() {
            if (mc < 3) return;
            const double cx = Sx / mc, cy = Sy / mc, cz = Sz / mc;
            double l0, nv[3], tr;
            eig_smallest(Sxx - mc * cx * cx, Syy - mc * cy * cy, Szz - mc * cz * cz, Sxy - mc * cx * cy,
                         Sxz - mc * cx * cz, Syz - mc * cy * cz, l0, nv, tr);
            fn = lower_hemisphere({nv[0], nv[1], nv[2]});
            fc = {ref.x + cx, ref.y + cy, ref.z + cz};
        };
        q.clear();
        q.push_back(seed);
        vis[static_cast<size_t>(seed)] = 1;
        size_t head = 0;
        int since = 0;
        while (head < q.size()) {
            const int j = q[head++];
            mem.push_back(j);
            const double dx = P[static_cast<size_t>(j)].x - ref.x, dy = P[static_cast<size_t>(j)].y - ref.y,
                         dz = P[static_cast<size_t>(j)].z - ref.z;
            Sx += dx; Sy += dy; Sz += dz;
            Sxx += dx * dx; Syy += dy * dy; Szz += dz * dz; Sxy += dx * dy; Sxz += dx * dz; Syz += dy * dz;
            ++mc;
            if (++since >= 64 && mc >= 16) { refit(); since = 0; }
            for (int t = 0; t < K; ++t) {
                const int x = knn[static_cast<size_t>(j) * static_cast<size_t>(K) + static_cast<size_t>(t)];
                if (x < 0) break;
                if (vis[static_cast<size_t>(x)] || std::fabs(dot(R.normals[static_cast<size_t>(x)], fn)) < cos_max)
                    continue;
                const P3 v{P[static_cast<size_t>(x)].x - fc.x, P[static_cast<size_t>(x)].y - fc.y,
                           P[static_cast<size_t>(x)].z - fc.z};
                if (std::fabs(dot(v, fn)) > band) continue;
                vis[static_cast<size_t>(x)] = 1;
                q.push_back(x);
            }
        }
        if (static_cast<int>(mem.size()) < o.min_facet) continue;
        refit();
        Facet f;
        f.pole = fn;
        f.centroid = fc;
        dip_dipdir(fn, f.dip, f.dipdir);
        f.points = std::move(mem);
        R.facets.push_back(std::move(f));
    }
    const int F = static_cast<int>(R.facets.size());
    R.facet_set.assign(static_cast<size_t>(F), -1);
    if (F == 0) return R;
    // Watson axial mean shift: strided facet-pole seeds + a 96-point Fibonacci hemisphere grid
    std::vector<double> wt(static_cast<size_t>(F));
    for (int i = 0; i < F; ++i)
        wt[static_cast<size_t>(i)] = static_cast<double>(std::max<size_t>(1, R.facets[static_cast<size_t>(i)].points.size()));
    const double sinbw = std::max(1e-4, std::sin(o.bandwidth_deg * kD2R)), kappa = 1.0 / (sinbw * sinbw);
    const int nfib = 96, max_stride = 160, stride = std::max(1, (F + max_stride - 1) / max_stride);
    const int nstr = (F + stride - 1) / stride;
    const double ga = kPi * (3.0 - std::sqrt(5.0));
    std::vector<P3> modes;
    for (int si = 0; si < nstr + nfib; ++si) {
        P3 m;
        if (si < nstr) m = R.facets[static_cast<size_t>(si * stride)].pole;
        else {
            const int k = si - nstr;
            const double zz = 1.0 - (k + 0.5) * 2.0 / nfib, rr = std::sqrt(std::max(0.0, 1.0 - zz * zz));
            m = lower_hemisphere({rr * std::cos(ga * k), rr * std::sin(ga * k), zz});
        }
        for (int it = 0; it < 60; ++it) {
            double sx = 0, sy = 0, sz = 0;
            for (int j = 0; j < F; ++j) {
                const P3& pj = R.facets[static_cast<size_t>(j)].pole;
                const double d = dot(m, pj), w = wt[static_cast<size_t>(j)] * std::exp(kappa * (d * d - 1)),
                             sg = d >= 0 ? 1.0 : -1.0;
                sx += w * sg * pj.x; sy += w * sg * pj.y; sz += w * sg * pj.z;
            }
            const double L = std::sqrt(sx * sx + sy * sy + sz * sz);
            if (L < 1e-12) break;
            const P3 mn{sx / L, sy / L, sz / L};
            const bool done = axial_deg(mn, m) < 0.02;
            m = mn;
            if (done) break;
        }
        modes.push_back(lower_hemisphere(m));
    }
    std::vector<P3> kept;                                   // greedy merge: kept modes pairwise >= merge_deg apart
    for (const P3& md : modes) {
        bool close = false;
        for (const P3& s : kept)
            if (axial_deg(md, s) < o.merge_deg) { close = true; break; }
        if (!close) kept.push_back(md);
    }
    std::vector<int> asg(static_cast<size_t>(F));
    std::vector<int> sc(kept.size(), 0);
    std::vector<double> spt(kept.size(), 0.0);
    double facet_pts = 0;
    for (int i = 0; i < F; ++i) {
        int b = 0;
        double ba = 1e9;
        for (size_t k = 0; k < kept.size(); ++k) {
            const double a = axial_deg(R.facets[static_cast<size_t>(i)].pole, kept[k]);
            if (a < ba) { ba = a; b = static_cast<int>(k); }
        }
        asg[static_cast<size_t>(i)] = b;
        ++sc[static_cast<size_t>(b)];
        spt[static_cast<size_t>(b)] += wt[static_cast<size_t>(i)];
        facet_pts += wt[static_cast<size_t>(i)];
    }
    std::vector<int> keep;
    for (size_t k = 0; k < kept.size(); ++k)
        if (sc[k] >= o.min_set && (facet_pts <= 0 || spt[k] / facet_pts >= o.min_share)) keep.push_back(static_cast<int>(k));
    std::stable_sort(keep.begin(), keep.end(), [&](int a, int b) {
        return spt[static_cast<size_t>(a)] > spt[static_cast<size_t>(b)];
    });
    std::vector<int> kmap(kept.size(), -1);
    for (size_t ki = 0; ki < keep.size(); ++ki) {
        const int k = keep[ki];
        kmap[static_cast<size_t>(k)] = static_cast<int>(ki);
        double sx = 0, sy = 0, sz = 0;
        for (int i = 0; i < F; ++i) {
            if (asg[static_cast<size_t>(i)] != k) continue;
            const P3& pi = R.facets[static_cast<size_t>(i)].pole;
            const double sg = dot(kept[static_cast<size_t>(k)], pi) >= 0 ? 1.0 : -1.0;
            sx += wt[static_cast<size_t>(i)] * sg * pi.x;
            sy += wt[static_cast<size_t>(i)] * sg * pi.y;
            sz += wt[static_cast<size_t>(i)] * sg * pi.z;
        }
        JointSet s;
        s.pole = lower_hemisphere({sx, sy, sz});
        dip_dipdir(s.pole, s.dip, s.dipdir);
        s.facets = sc[static_cast<size_t>(k)];
        s.point_share = facet_pts > 0 ? spt[static_cast<size_t>(k)] / facet_pts : 0.0;
        // ISRM spacing: facet offsets along the pole grouped into distinct joints (a gap above
        // max(8 x median gap, 2 x point spacing) starts a new joint); spacing = extent / joints
        std::vector<double> offs;
        for (int i = 0; i < F; ++i)
            if (asg[static_cast<size_t>(i)] == k) offs.push_back(dot(R.facets[static_cast<size_t>(i)].centroid, s.pole));
        std::sort(offs.begin(), offs.end());
        if (offs.size() >= 2) {
            std::vector<double> g;
            for (size_t i = 1; i < offs.size(); ++i)
                if (offs[i] - offs[i - 1] > 1e-9) g.push_back(offs[i] - offs[i - 1]);
            double thr = 2.0 * R.point_spacing;
            if (!g.empty()) {
                std::vector<double> gs = g;
                std::sort(gs.begin(), gs.end());
                thr = std::max(8.0 * gs[gs.size() / 2], 2.0 * R.point_spacing);
            }
            int joints = 1;
            for (double d : g)
                if (d > thr) ++joints;
            s.spacing = (offs.back() - offs.front()) / joints;
        }
        R.sets.push_back(s);
    }
    for (int i = 0; i < F; ++i) R.facet_set[static_cast<size_t>(i)] = kmap[static_cast<size_t>(asg[static_cast<size_t>(i)])];
    return R;
}

}  // namespace lithocam
