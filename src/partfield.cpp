// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Conservative distance field of convex pieces and capsule clearance proofs (see include/lithocam/partfield.hpp
// for the bounds and their proofs).
#include "lithocam/partfield.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "parallel.hpp"

namespace lithocam {

namespace {

std::atomic<unsigned long long> g_poses{0}, g_proven{0}, g_capsules{0}, g_lookups{0};

constexpr float kBig = 1e30f;
constexpr double kSqrt3 = 1.7320508075688772;

struct Piece {
    double lo[3], hi[3];
    std::vector<double> nx, ny, nz, h;   // unit directions and support values
};

inline double max3(double a, double b, double c) { return std::max(a, std::max(b, c)); }

// Squared Euclidean distance transform of one line (unit spacing), Felzenszwalb and Huttenlocher, "Distance
// transforms of sampled functions", Theory of Computing 8 (2012). f, d of length n; v, z scratch (n, n + 1).
void edt_line(const float* f, std::size_t stride, int n, float* d, std::size_t dstride, std::vector<int>& v,
              std::vector<double>& z, std::vector<double>& fv) {
    for (int q = 0; q < n; ++q) fv[q] = f[static_cast<std::size_t>(q) * stride];
    int k = 0;
    // skip a line with no finite sample
    bool any = false;
    for (int q = 0; q < n; ++q)
        if (fv[q] < 0.5 * kBig) {
            any = true;
            break;
        }
    if (!any) {
        for (int q = 0; q < n; ++q) d[static_cast<std::size_t>(q) * dstride] = kBig;
        return;
    }
    // only finite samples take part in the lower envelope
    int first = 0;
    while (fv[first] >= 0.5 * kBig) ++first;
    v[0] = first;
    z[0] = -std::numeric_limits<double>::infinity();
    z[1] = std::numeric_limits<double>::infinity();
    for (int q = first + 1; q < n; ++q) {
        if (fv[q] >= 0.5 * kBig) continue;
        double s;
        for (;;) {
            const int p = v[k];
            s = ((fv[q] + double(q) * q) - (fv[p] + double(p) * p)) / (2.0 * q - 2.0 * p);
            if (s <= z[k] && k > 0) {
                --k;
                continue;
            }
            if (s <= z[k]) {   // k == 0: the new parabola replaces the first
                v[0] = q;
                z[0] = -std::numeric_limits<double>::infinity();
                z[1] = std::numeric_limits<double>::infinity();
                s = std::numeric_limits<double>::quiet_NaN();
            }
            break;
        }
        if (std::isnan(s)) continue;
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = std::numeric_limits<double>::infinity();
    }
    k = 0;
    for (int q = 0; q < n; ++q) {
        while (z[k + 1] < q) ++k;
        const double dq = double(q - v[k]);
        const double val = dq * dq + fv[v[k]];
        d[static_cast<std::size_t>(q) * dstride] = static_cast<float>(val);   // integers below 2^24: exact
    }
}

}  // namespace

void edt_sq_3d(float* data, std::size_t nx, std::size_t ny, std::size_t nz, int threads) {
    const std::size_t nxy = nx * ny;
    if (nx * ny * nz == 0) return;
    // x (fastest axis), then y, then z; lines in parallel, each by edt_line
    detail::parallel_blocks(ny * nz, threads, [&](std::size_t b, std::size_t e, int) {
        std::vector<int> v(nx + 1);
        std::vector<double> z(nx + 2), fv(nx);
        std::vector<float> out(nx);
        for (std::size_t L = b; L < e; ++L) {
            float* row = data + L * nx;
            edt_line(row, 1, static_cast<int>(nx), out.data(), 1, v, z, fv);
            std::copy(out.begin(), out.end(), row);
        }
    });
    detail::parallel_blocks(nx * nz, threads, [&](std::size_t b, std::size_t e, int) {
        std::vector<int> v(ny + 1);
        std::vector<double> z(ny + 2), fv(ny);
        std::vector<float> out(ny);
        for (std::size_t L = b; L < e; ++L) {
            const std::size_t k = L / nx, i = L % nx;
            float* col = data + k * nxy + i;
            edt_line(col, nx, static_cast<int>(ny), out.data(), 1, v, z, fv);
            for (std::size_t j = 0; j < ny; ++j) col[j * nx] = out[j];
        }
    });
    detail::parallel_blocks(nxy, threads, [&](std::size_t b, std::size_t e, int) {
        std::vector<int> v(nz + 1);
        std::vector<double> z(nz + 2), fv(nz);
        std::vector<float> out(nz);
        for (std::size_t L = b; L < e; ++L) {
            float* col = data + L;
            edt_line(col, nxy, static_cast<int>(nz), out.data(), 1, v, z, fv);
            for (std::size_t k = 0; k < nz; ++k) col[k * nxy] = out[k];
        }
    });
}

void stone_grid_bound(const double* P, std::size_t n, const float* g, const std::uint8_t* hot,
                      const std::int64_t shape[3], const double og[3], double cell, double h, double* out,
                      std::uint8_t* inside, int threads) {
    const std::int64_t n0 = shape[0], n1 = shape[1], n2 = shape[2];
    const std::size_t sy = static_cast<std::size_t>(n1 * n2), sz = static_cast<std::size_t>(n2);
    const std::size_t hy = static_cast<std::size_t>((n1 - 1) * (n2 - 1)), hz = static_cast<std::size_t>(n2 - 1);
    const double lim[3] = {double(n0 - 1), double(n1 - 1), double(n2 - 1)};
    detail::parallel_blocks(n, threads, [&](std::size_t b, std::size_t e, int) {
        for (std::size_t k = b; k < e; ++k) {
            const double* p = P + 3 * k;
            double u[3], t[3];
            std::int64_t i[3];
            bool in = true;
            for (int d = 0; d < 3; ++d) {
                u[d] = (p[d] - og[d]) / cell;                                   // (P - og) / cell
                const double fl = std::isfinite(u[d]) ? std::floor(u[d]) : -1.0;
                // numpy: i0 = int64(fl), inside = 0 <= i0 < shape - 1 (fl is a whole number, so the same test)
                if (!(fl >= 0.0 && fl < lim[d])) {
                    in = false;
                    break;
                }
                i[d] = static_cast<std::int64_t>(fl);
            }
            inside[k] = in ? 1 : 0;
            if (!in) {
                out[k] = 0.0;
                continue;
            }
            for (int d = 0; d < 3; ++d) t[d] = u[d] - static_cast<double>(i[d]);
            const double tx = t[0], ty = t[1], tz = t[2];
            const std::size_t c = static_cast<std::size_t>(i[0]) * sy + static_cast<std::size_t>(i[1]) * sz +
                                  static_cast<std::size_t>(i[2]);
            const double mx = 1.0 - tx, my = 1.0 - ty, mz = 1.0 - tz;
            const double c00 = double(g[c]) * mx + double(g[c + sy]) * tx;
            const double c01 = double(g[c + 1]) * mx + double(g[c + sy + 1]) * tx;
            const double c10 = double(g[c + sz]) * mx + double(g[c + sy + sz]) * tx;
            const double c11 = double(g[c + sz + 1]) * mx + double(g[c + sy + sz + 1]) * tx;
            const double v = (c00 * my + c10 * ty) * mz + (c01 * my + c11 * ty) * tz;
            const double s = (t[0] * (1.0 - t[0]) + t[1] * (1.0 - t[1])) + t[2] * (1.0 - t[2]);   // numpy's order
            const double err = cell * std::sqrt(s);
            const std::size_t ch = static_cast<std::size_t>(i[0]) * hy + static_cast<std::size_t>(i[1]) * hz +
                                   static_cast<std::size_t>(i[2]);
            out[k] = hot[ch] ? -h : v - err;
        }
    });
}

namespace {

// Distance from p to the solid finite cylinder (stock_guard._cyl_dist_rows; a bound for culling only).
inline double cyl_dist(const double p[3], const double* tip, const double* a, double r, double t0, double t1) {
    const double v0 = p[0] - tip[0], v1 = p[1] - tip[1], v2 = p[2] - tip[2];
    const double t = v0 * a[0] + v1 * a[1] + v2 * a[2];
    const double w0 = v0 - t * a[0], w1 = v1 - t * a[1], w2 = v2 - t * a[2];
    const double dr = std::sqrt(w0 * w0 + w1 * w1 + w2 * w2) - r;
    const double dt = std::max(t0 - t, t - t1);
    if (std::isnan(dr) || std::isnan(dt)) return std::numeric_limits<double>::quiet_NaN();
    if (dr <= 0 && dt <= 0) return std::max(dr, dt);
    return std::hypot(std::max(dr, 0.0), std::max(dt, 0.0));
}

}  // namespace

void cylinder_candidates(const CylinderGrid& G, std::size_t n, const double* tips, const double* axes, const double* r,
                         const double* t0, const double* t1, const std::int64_t* box, double h, double eps,
                         std::vector<std::int64_t>& count, std::vector<std::int32_t>& nodes, int threads) {
    count.assign(n, 0);
    nodes.clear();
    const int nt = detail::thread_count(threads, n);
    std::vector<std::vector<std::int32_t>> part(static_cast<std::size_t>(nt));
    const std::int64_t b0 = G.b0, b1 = G.b1;
    const double hd0 = (b0 - 1) / 2.0 * G.cell * kSqrt3, hd1 = (b1 - 1) / 2.0 * G.cell * kSqrt3;
    const std::int64_t* m0 = G.m0;
    const std::int64_t* m1 = G.m1;
    detail::parallel_blocks(n, nt, [&](std::size_t b, std::size_t e, int w) {
        std::vector<std::int32_t>& outv = part[static_cast<std::size_t>(w)];
        std::vector<std::int64_t> B0, B1;     // block indices (linear) kept per level
        std::vector<double> D0, D1, dn;
        std::vector<std::int32_t> cand;
        for (std::size_t j = b; j < e; ++j) {
            const std::int64_t* lo = box + 6 * j;
            const std::int64_t* hi = lo + 3;
            if (hi[0] <= lo[0] || hi[1] <= lo[1] || hi[2] <= lo[2]) continue;
            const double* tip = tips + 3 * j;
            const double* a = axes + 3 * j;
            double U = std::numeric_limits<double>::infinity();
            bool nan = false;
            auto level = [&](std::int64_t bs, double hd, const std::int64_t bx[3], std::vector<double>& D) {
                const double c[3] = {G.origin[0] + (bx[0] * bs + (bs - 1) / 2.0) * G.cell,
                                     G.origin[1] + (bx[1] * bs + (bs - 1) / 2.0) * G.cell,
                                     G.origin[2] + (bx[2] * bs + (bs - 1) / 2.0) * G.cell};
                const double d = cyl_dist(c, tip, a, r[j], t0[j], t1[j]);
                if (std::isnan(d)) nan = true;
                bool full = true;
                for (int k = 0; k < 3; ++k)
                    if (bx[k] * bs < lo[k] || std::min(bx[k] * bs + bs, G.shape[k]) > hi[k]) full = false;
                if (full && d + hd < U) U = d + hd;
                D.push_back(d);
            };
            auto keep = [&](double d, double hd) { return nan || !(d - hd > U + h + eps); };
            // coarse blocks with stone in the box
            B0.clear();
            D0.clear();
            std::int64_t q0[3], q1[3];
            for (int k = 0; k < 3; ++k) {
                q0[k] = lo[k] / b0;
                q1[k] = (hi[k] - 1) / b0 + 1;
            }
            for (std::int64_t x = q0[0]; x < q1[0]; ++x)
                for (std::int64_t y = q0[1]; y < q1[1]; ++y)
                    for (std::int64_t z = q0[2]; z < q1[2]; ++z) {
                        const std::int64_t L = (x * m0[1] + y) * m0[2] + z;
                        if (!G.has0[L]) continue;
                        const std::int64_t bx[3] = {x, y, z};
                        B0.push_back(L);
                        level(b0, hd0, bx, D0);
                    }
            if (B0.empty()) continue;
            // their children (half the side) holding stone, of the coarse blocks kept
            B1.clear();
            D1.clear();
            const std::int64_t f = b0 / b1;
            for (std::size_t i = 0; i < B0.size(); ++i) {
                if (!keep(D0[i], hd0)) continue;
                const std::int64_t L = B0[i];
                const std::int64_t X = L / (m0[1] * m0[2]), Y = (L / m0[2]) % m0[1], Z = L % m0[2];
                for (std::int64_t dx = 0; dx < f; ++dx)
                    for (std::int64_t dy = 0; dy < f; ++dy)
                        for (std::int64_t dz = 0; dz < f; ++dz) {
                            const std::int64_t bx[3] = {X * f + dx, Y * f + dy, Z * f + dz};
                            const std::int64_t L1 = (bx[0] * m1[1] + bx[1]) * m1[2] + bx[2];
                            if (!G.has1[L1]) continue;
                            B1.push_back(L1);
                            level(b1, hd1, bx, D1);
                        }
            }
            // the stone nodes of the fine blocks kept, in the box, and their distances
            cand.clear();
            dn.clear();
            double dmin = std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < B1.size(); ++i) {
                if (!keep(D1[i], hd1)) continue;
                const std::int64_t L1 = B1[i];
                for (std::int64_t s = G.start[L1]; s < G.start[L1 + 1]; ++s) {
                    const std::int32_t* g = G.nodes + 3 * s;
                    if (g[0] < lo[0] || g[1] < lo[1] || g[2] < lo[2] || g[0] >= hi[0] || g[1] >= hi[1] ||
                        g[2] >= hi[2])
                        continue;
                    const double p[3] = {G.origin[0] + g[0] * G.cell, G.origin[1] + g[1] * G.cell,
                                         G.origin[2] + g[2] * G.cell};
                    const double d = cyl_dist(p, tip, a, r[j], t0[j], t1[j]);
                    if (std::isnan(d)) nan = true;
                    else if (d < dmin) dmin = d;
                    cand.insert(cand.end(), g, g + 3);
                    dn.push_back(d);
                }
            }
            // a node with d - h > dmin + eps is neither asked (d - h < dmin) nor the least one
            std::int64_t c = 0;
            for (std::size_t i = 0; i < dn.size(); ++i) {
                if (!nan && dn[i] - h > dmin + eps) continue;
                outv.insert(outv.end(), cand.begin() + 3 * i, cand.begin() + 3 * i + 3);
                ++c;
            }
            count[j] = c;
        }
    });
    std::size_t tot = 0;
    for (const auto& p : part) tot += p.size();
    nodes.reserve(tot);
    for (const auto& p : part) nodes.insert(nodes.end(), p.begin(), p.end());
}
double PartField::error_bound() const { return kSqrt3 * cell + eps; }

double PartField::lower_bound(const double* p) const {
    const double dx = std::max({box_lo[0] - p[0], 0.0, p[0] - box_hi[0]});
    const double dy = std::max({box_lo[1] - p[1], 0.0, p[1] - box_hi[1]});
    const double dz = std::max({box_lo[2] - p[2], 0.0, p[2] - box_hi[2]});
    const double bd = std::sqrt(dx * dx + dy * dy + dz * dz) - eps;
    if (dist.empty()) return bd;
    double u[3];
    int i[3];
    double t[3];
    for (int a = 0; a < 3; ++a) {
        u[a] = (p[a] - origin[a]) / cell;
        if (!(u[a] >= 0.0) || u[a] > double(n[a] - 1)) return bd;
        i[a] = std::min(static_cast<int>(u[a]), n[a] - 2);
        t[a] = u[a] - i[a];
    }
    const std::size_t nx = static_cast<std::size_t>(n[0]), nxy = nx * static_cast<std::size_t>(n[1]);
    const std::size_t base = static_cast<std::size_t>(i[2]) * nxy + static_cast<std::size_t>(i[1]) * nx + i[0];
    const float* D = dist.data();
    const double c000 = D[base], c100 = D[base + 1], c010 = D[base + nx], c110 = D[base + nx + 1];
    const double c001 = D[base + nxy], c101 = D[base + nxy + 1], c011 = D[base + nxy + nx],
                 c111 = D[base + nxy + nx + 1];
    if (c000 >= 0.5 * kBig) return bd;     // no marked node anywhere (cannot happen with pieces)
    const double x0 = c000 + (c100 - c000) * t[0], x1 = c010 + (c110 - c010) * t[0];
    const double x2 = c001 + (c101 - c001) * t[0], x3 = c011 + (c111 - c011) * t[0];
    const double y0 = x0 + (x1 - x0) * t[1], y1 = x2 + (x3 - x2) * t[1];
    const double val = y0 + (y1 - y0) * t[2];
    const double interp = cell * std::sqrt(t[0] * (1 - t[0]) + t[1] * (1 - t[1]) + t[2] * (1 - t[2]));
    const double g = val - interp - 0.5 * kSqrt3 * cell - eps;
    return std::max(g, bd);
}

PartField build_part_field(const double* verts, const std::int64_t* vert_off, const std::int32_t* faces,
                           const std::int64_t* face_off, std::size_t npieces, const FieldParams& params,
                           int threads) {
    if (!(params.cell > 0)) throw std::invalid_argument("build_part_field: cell must be > 0");
    PartField f;
    f.eps = params.eps;
    f.pieces = npieces;
    std::vector<Piece> P(npieces);
    for (int a = 0; a < 3; ++a) {
        f.box_lo[a] = std::numeric_limits<double>::infinity();
        f.box_hi[a] = -std::numeric_limits<double>::infinity();
    }
    detail::parallel_blocks(npieces, threads, [&](std::size_t b, std::size_t e, int) {
        for (std::size_t k = b; k < e; ++k) {
            Piece& pc = P[k];
            const double* V = verts + 3 * vert_off[k];
            const std::int64_t nv = vert_off[k + 1] - vert_off[k];
            for (int a = 0; a < 3; ++a) {
                pc.lo[a] = std::numeric_limits<double>::infinity();
                pc.hi[a] = -std::numeric_limits<double>::infinity();
            }
            for (std::int64_t q = 0; q < nv; ++q)
                for (int a = 0; a < 3; ++a) {
                    pc.lo[a] = std::min(pc.lo[a], V[3 * q + a]);
                    pc.hi[a] = std::max(pc.hi[a], V[3 * q + a]);
                }
            auto add_dir = [&](double x, double y, double z) {
                const double L = std::sqrt(x * x + y * y + z * z);
                if (!(L > 1e-12)) return;
                x /= L, y /= L, z /= L;
                for (int s = 0; s < 2; ++s) {
                    const double sx = s ? -x : x, sy = s ? -y : y, sz = s ? -z : z;
                    double h = -std::numeric_limits<double>::infinity();
                    for (std::int64_t q = 0; q < nv; ++q)
                        h = std::max(h, sx * V[3 * q] + sy * V[3 * q + 1] + sz * V[3 * q + 2]);
                    pc.nx.push_back(sx), pc.ny.push_back(sy), pc.nz.push_back(sz), pc.h.push_back(h);
                }
            };
            add_dir(1, 0, 0), add_dir(0, 1, 0), add_dir(0, 0, 1);
            // face normals (Newell) of the piece's hull faces
            for (std::int64_t c = face_off[k]; c < face_off[k + 1];) {
                const int cnt = faces[c];
                if (cnt < 3 || c + cnt >= face_off[k + 1] + 0) {
                    if (cnt < 3) {
                        c += 1 + std::max(cnt, 0);
                        continue;
                    }
                }
                double x = 0, y = 0, z = 0;
                for (int m = 0; m < cnt; ++m) {
                    const int ia = faces[c + 1 + m], ib = faces[c + 1 + (m + 1) % cnt];
                    if (ia < 0 || ib < 0 || ia >= nv || ib >= nv) continue;
                    const double* A = V + 3 * ia;
                    const double* B = V + 3 * ib;
                    x += (A[1] - B[1]) * (A[2] + B[2]);
                    y += (A[2] - B[2]) * (A[0] + B[0]);
                    z += (A[0] - B[0]) * (A[1] + B[1]);
                }
                add_dir(x, y, z);
                c += 1 + cnt;
            }
        }
    });
    for (std::size_t k = 0; k < npieces; ++k)
        for (int a = 0; a < 3; ++a) {
            if (vert_off[k + 1] == vert_off[k]) continue;
            f.box_lo[a] = std::min(f.box_lo[a], P[k].lo[a]);
            f.box_hi[a] = std::max(f.box_hi[a], P[k].hi[a]);
        }
    if (!(f.box_lo[0] <= f.box_hi[0])) {   // no vertices: an empty field (lower_bound = +inf like distance)
        f.cell = params.cell;
        return f;
    }
    // grid
    double cell = params.cell;
    for (int tries = 0;; ++tries) {
        double tot = 1;
        for (int a = 0; a < 3; ++a) {
            f.origin[a] = f.box_lo[a] - params.pad;
            f.n[a] = static_cast<int>(std::ceil((f.box_hi[a] + params.pad - f.origin[a]) / cell)) + 1;
            f.n[a] = std::max(f.n[a], 2);
            tot *= f.n[a];
        }
        if (tot <= double(params.max_nodes) || tries > 60) break;
        cell *= 1.25;
    }
    f.cell = cell;
    const std::size_t nx = f.n[0], ny = f.n[1], nz = f.n[2], nxy = nx * ny, ntot = nxy * nz;
    f.dist.assign(ntot, kBig);
    const double hmark = 0.5 * kSqrt3 * cell;
    // mark nodes: x slabs in parallel (each node written by one worker only)
    std::vector<std::size_t> marked_per(static_cast<std::size_t>(detail::thread_count(threads, nx)), 0);
    detail::parallel_blocks(nx, threads, [&](std::size_t ib, std::size_t ie, int w) {
        std::size_t cnt = 0;
        for (const Piece& pc : P) {
            if (pc.nx.empty()) continue;
            auto rng = [&](int a, double lo, double hi, int& r0, int& r1) {
                r0 = std::max(0, static_cast<int>(std::ceil((lo - hmark - f.origin[a]) / cell - 1e-9)));
                r1 = std::min(f.n[a] - 1, static_cast<int>(std::floor((hi + hmark - f.origin[a]) / cell + 1e-9)));
            };
            int i0, i1, j0, j1, k0, k1;
            rng(0, pc.lo[0], pc.hi[0], i0, i1);
            rng(1, pc.lo[1], pc.hi[1], j0, j1);
            rng(2, pc.lo[2], pc.hi[2], k0, k1);
            i0 = std::max<int>(i0, static_cast<int>(ib));
            i1 = std::min<int>(i1, static_cast<int>(ie) - 1);
            if (i0 > i1 || j0 > j1 || k0 > k1) continue;
            const std::size_t nd = pc.h.size();
            for (int k = k0; k <= k1; ++k) {
                const double gz = f.origin[2] + k * cell;
                for (int j = j0; j <= j1; ++j) {
                    const double gy = f.origin[1] + j * cell;
                    for (int i = i0; i <= i1; ++i) {
                        const std::size_t idx = static_cast<std::size_t>(k) * nxy + static_cast<std::size_t>(j) * nx + i;
                        if (f.dist[idx] == 0.0f) continue;
                        const double gx = f.origin[0] + i * cell;
                        bool in = true;
                        for (std::size_t q = 0; q < nd; ++q)
                            if (pc.nx[q] * gx + pc.ny[q] * gy + pc.nz[q] * gz - pc.h[q] > hmark) {
                                in = false;
                                break;
                            }
                        if (in) {
                            f.dist[idx] = 0.0f;
                            ++cnt;
                        }
                    }
                }
            }
        }
        marked_per[static_cast<std::size_t>(w)] = cnt;
    });
    for (auto c : marked_per) f.marked += c;
    // squared EDT along x, then y, then z (node units)
    edt_sq_3d(f.dist.data(), nx, ny, nz, threads);
    // distances, rounded down to float
    detail::parallel_blocks(ntot, threads, [&](std::size_t b, std::size_t e, int) {
        for (std::size_t q = b; q < e; ++q) {
            const float s2 = f.dist[q];
            if (s2 >= 0.5f * kBig) continue;
            const double d = std::sqrt(static_cast<double>(s2)) * cell;
            float fd = static_cast<float>(d);
            if (static_cast<double>(fd) > d) fd = std::nextafter(fd, -std::numeric_limits<float>::infinity());
            f.dist[q] = fd;
        }
    });
    return f;
}

FieldCounters field_counters() {
    FieldCounters c;
    c.poses = g_poses.load(std::memory_order_relaxed);
    c.proven = g_proven.load(std::memory_order_relaxed);
    c.capsules = g_capsules.load(std::memory_order_relaxed);
    c.lookups = g_lookups.load(std::memory_order_relaxed);
    return c;
}

void reset_field_counters() {
    g_poses = 0;
    g_proven = 0;
    g_capsules = 0;
    g_lookups = 0;
}

bool capsule_free(const PartField& f, const double* a, const double* b, double r, double margin,
                  unsigned long long* lookups, double* clearance) {
    const double d[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const double L = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const double min_step = std::max(1e-6, 0.05 * f.cell);
    const double need = r + margin;
    double t = 0;
    unsigned long long cnt = 0;
    bool ok = true;
    double cert = std::numeric_limits<double>::infinity();
    for (int it = 0; it < 100000; ++it) {
        const double s = L > 0 ? std::min(t, L) / L : 0.0;
        const double x[3] = {a[0] + d[0] * s, a[1] + d[1] * s, a[2] + d[2] * s};
        const double lb = f.lower_bound(x);
        const double c = lb - need;
        ++cnt;
        if (!(c >= min_step)) {
            ok = false;
            break;
        }
        // with a clearance wanted the walk advances by half the free radius: every point within `step` of x keeps
        // lb - step >= need + step of distance, so the capsule's certified clearance is min(lb - step) - r
        const double step = clearance ? std::max(min_step, 0.5 * c) : c;
        if (clearance) cert = std::min(cert, lb - step - r);
        if (t + step >= L) break;   // the ball around x reaches past b
        t += step;
        if (it == 99999) ok = false;
    }
    if (lookups) *lookups += cnt;
    if (clearance) *clearance = ok ? cert : -std::numeric_limits<double>::infinity();
    return ok;
}

namespace {

inline void apply(const double* T, const double* p, double* o) {
    o[0] = T[0] * p[0] + T[1] * p[1] + T[2] * p[2] + T[3];
    o[1] = T[4] * p[0] + T[5] * p[1] + T[6] * p[2] + T[7];
    o[2] = T[8] * p[0] + T[9] * p[1] + T[10] * p[2] + T[11];
}

}  // namespace

void field_check_poses(const PartField& f, const Capsule* caps, std::size_t ncaps, const double* X, std::size_t N,
                       std::size_t L, double margin, std::uint8_t* out, int threads, double* clear) {
    std::atomic<unsigned long long> proven{0}, capsules{0}, lookups{0};
    detail::parallel_blocks(N, threads, [&](std::size_t b, std::size_t e, int) {
        unsigned long long pr = 0, cs = 0, lk = 0;
        for (std::size_t i = b; i < e; ++i) {
            bool free = true;
            double cmin = std::numeric_limits<double>::infinity();
            for (std::size_t c = 0; c < ncaps && free; ++c) {
                const Capsule& C = caps[c];
                if (C.link < 0 || static_cast<std::size_t>(C.link) >= L) {
                    free = false;
                    break;
                }
                const double* T = X + (i * L + static_cast<std::size_t>(C.link)) * 12;
                double A[3], B[3];
                apply(T, C.a, A);
                apply(T, C.b, B);
                ++cs;
                double cc = 0;
                free = capsule_free(f, A, B, C.r, margin, &lk, clear ? &cc : nullptr);
                if (clear) cmin = std::min(cmin, cc);
            }
            out[i] = free ? 1 : 0;
            if (clear) clear[i] = free ? cmin : -std::numeric_limits<double>::infinity();
            pr += free;
        }
        proven += pr;
        capsules += cs;
        lookups += lk;
    });
    g_poses += N;
    g_proven += proven.load();
    g_capsules += capsules.load();
    g_lookups += lookups.load();
}

void field_check_swept(const PartField& f, const Capsule* caps, std::size_t ncaps, const double* XA,
                       const double* XB, std::size_t N, std::size_t L, double margin, std::uint8_t* out,
                       int threads) {
    std::atomic<unsigned long long> proven{0}, capsules{0}, lookups{0};
    detail::parallel_blocks(N, threads, [&](std::size_t b, std::size_t e, int) {
        unsigned long long pr = 0, cs = 0, lk = 0;
        for (std::size_t i = b; i < e; ++i) {
            bool free = true;
            for (std::size_t c = 0; c < ncaps && free; ++c) {
                const Capsule& C = caps[c];
                if (C.link < 0 || static_cast<std::size_t>(C.link) >= L) {
                    free = false;
                    break;
                }
                const std::size_t off = (i * L + static_cast<std::size_t>(C.link)) * 12;
                double A0[3], A1[3], B0[3], B1[3];
                apply(XA + off, C.a, A0);
                apply(XA + off, C.b, A1);
                apply(XB + off, C.a, B0);
                apply(XB + off, C.b, B1);
                const double M0[3] = {(A0[0] + B0[0]) / 2, (A0[1] + B0[1]) / 2, (A0[2] + B0[2]) / 2};
                const double M1[3] = {(A1[0] + B1[0]) / 2, (A1[1] + B1[1]) / 2, (A1[2] + B1[2]) / 2};
                auto dd = [](const double* p, const double* q) {
                    return std::sqrt((p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) +
                                     (p[2] - q[2]) * (p[2] - q[2]));
                };
                const double D = std::max(dd(A0, B0), dd(A1, B1));
                ++cs;
                free = capsule_free(f, M0, M1, C.r + 0.5 * D, margin, &lk);
            }
            out[i] = free ? 1 : 0;
            pr += free;
        }
        proven += pr;
        capsules += cs;
        lookups += lk;
    });
    g_poses += N;
    g_proven += proven.load();
    g_capsules += capsules.load();
    g_lookups += lookups.load();
}

}  // namespace lithocam
