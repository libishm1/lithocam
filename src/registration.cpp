// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
// Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
//
// See include/lithocam/registration.hpp for the method and the citations.
#include "lithocam/registration.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <utility>

namespace lithocam {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr std::int64_t kAxis = std::int64_t{1} << 21;   // cells per axis representable in a key

void check_xyz(const std::vector<double>& v, const char* name) {
    if (v.size() % 3 != 0) throw std::invalid_argument(std::string(name) + ": size must be a multiple of 3");
    for (double x : v)
        if (!std::isfinite(x)) throw std::invalid_argument(std::string(name) + ": non-finite value");
}

// Run f(begin, end) over [0, n) on up to 16 threads; f must not throw.
thread_local bool in_parallel = false;     // nested parallel_for calls run serially

template <class F>
void parallel_for(std::size_t n, F&& f, std::size_t grain = 2048) {
    unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    std::size_t nt = std::min<std::size_t>(std::min(hw, 16u), (n + grain - 1) / grain);
    if (nt <= 1 || in_parallel) {
        f(std::size_t{0}, n);
        return;
    }
    std::vector<std::thread> th;
    std::size_t chunk = (n + nt - 1) / nt;
    for (std::size_t t = 0; t < nt; ++t) {
        std::size_t a = t * chunk, b = std::min(n, a + chunk);
        if (a >= b) break;
        th.emplace_back([&f, a, b] {
            in_parallel = true;
            f(a, b);
        });
    }
    for (auto& x : th) x.join();
}

// Symmetric eigen-decomposition by cyclic Jacobi rotations (n <= 6, row-major). w: eigenvalues; column c of V
// (V[r * n + c]) the unit eigenvector of w[c].
void jacobi(int n, double* A, double* w, double* V) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) V[i * n + j] = i == j ? 1.0 : 0.0;
    double norm = 0;
    for (int i = 0; i < n * n; ++i) norm += A[i] * A[i];
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) off += A[p * n + q] * A[p * n + q];
        if (off <= 1e-30 * norm || off == 0.0) break;
        for (int p = 0; p < n; ++p)
            for (int q = p + 1; q < n; ++q) {
                double apq = A[p * n + q];
                if (std::fabs(apq) < 1e-300) continue;
                double theta = (A[q * n + q] - A[p * n + p]) / (2 * apq);
                double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
                double c = 1 / std::sqrt(t * t + 1), s = t * c;
                for (int k = 0; k < n; ++k) {
                    double akp = A[k * n + p], akq = A[k * n + q];
                    A[k * n + p] = c * akp - s * akq;
                    A[k * n + q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {
                    double apk = A[p * n + k], aqk = A[q * n + k];
                    A[p * n + k] = c * apk - s * aqk;
                    A[q * n + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {
                    double vkp = V[k * n + p], vkq = V[k * n + q];
                    V[k * n + p] = c * vkp - s * vkq;
                    V[k * n + q] = s * vkp + c * vkq;
                }
            }
    }
    for (int i = 0; i < n; ++i) w[i] = A[i * n + i];
}

void rotvec_matrix(double rx, double ry, double rz, double R[9]) {
    double a = std::sqrt(rx * rx + ry * ry + rz * rz);
    double K[9] = {0, -rz, ry, rz, 0, -rx, -ry, rx, 0};
    double s, c2;                              // R = I + s K + c2 K^2 with K built from the unnormalised vector
    if (a < 1e-8) {
        s = 1 - a * a / 6;
        c2 = 0.5 - a * a / 24;
    } else {
        s = std::sin(a) / a;
        c2 = (1 - std::cos(a)) / (a * a);
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double k2 = 0;
            for (int m = 0; m < 3; ++m) k2 += K[i * 3 + m] * K[m * 3 + j];
            R[i * 3 + j] = (i == j ? 1.0 : 0.0) + s * K[i * 3 + j] + c2 * k2;
        }
}

Mat4 from_rt(const double R[9], double tx, double ty, double tz) {
    return Mat4{R[0], R[1], R[2], tx, R[3], R[4], R[5], ty, R[6], R[7], R[8], tz, 0, 0, 0, 1};
}

void apply(const Mat4& T, const double* p, double* out) {
    double x = p[0], y = p[1], z = p[2];
    out[0] = T[0] * x + T[1] * y + T[2] * z + T[3];
    out[1] = T[4] * x + T[5] * y + T[6] * z + T[7];
    out[2] = T[8] * x + T[9] * y + T[10] * z + T[11];
}

bool is_identity(const Mat4& T) {
    Mat4 I = identity4();
    for (int i = 0; i < 16; ++i)
        if (T[i] != I[i]) return false;
    return true;
}

std::vector<double> stride_subsample(const std::vector<double>& pts, std::size_t max_points) {
    std::size_t n = pts.size() / 3;
    if (max_points == 0 || n <= max_points) return pts;
    std::size_t stride = (n + max_points - 1) / max_points;
    std::vector<double> out;
    out.reserve(3 * (n / stride + 1));
    for (std::size_t i = 0; i < n; i += stride) out.insert(out.end(), pts.begin() + 3 * i, pts.begin() + 3 * i + 3);
    return out;
}

double bbox_diag(const std::vector<double>& a, const std::vector<double>& b) {
    double lo[3] = {kInf, kInf, kInf}, hi[3] = {-kInf, -kInf, -kInf};
    for (const auto* v : {&a, &b})
        for (std::size_t i = 0; i < v->size(); i += 3)
            for (int k = 0; k < 3; ++k) {
                lo[k] = std::min(lo[k], (*v)[i + k]);
                hi[k] = std::max(hi[k], (*v)[i + k]);
            }
    double s = 0;
    for (int k = 0; k < 3; ++k)
        if (hi[k] >= lo[k]) s += (hi[k] - lo[k]) * (hi[k] - lo[k]);
    return std::sqrt(s);
}

// Interquantile (5..95 %) extent diagonal: a few strays cannot inflate it (Frahan KB-14).
double robust_diag(const std::vector<double>& pts) {
    std::size_t n = pts.size() / 3;
    if (n < 3) return 0.0;
    std::vector<double> buf(n);
    double s = 0;
    for (int k = 0; k < 3; ++k) {
        for (std::size_t i = 0; i < n; ++i) buf[i] = pts[3 * i + k];
        std::sort(buf.begin(), buf.end());
        double d = buf[static_cast<std::size_t>(0.95 * static_cast<double>(n - 1))] -
                   buf[static_cast<std::size_t>(0.05 * static_cast<double>(n - 1))];
        s += d * d;
    }
    return std::sqrt(s);
}

double percentile(std::vector<double>& v, double p) {
    std::size_t n = v.size();
    double pos = p / 100.0 * static_cast<double>(n - 1);
    std::size_t lo = static_cast<std::size_t>(std::floor(pos));
    double frac = pos - static_cast<double>(lo);
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(lo), v.end());
    double a = v[lo];
    if (frac <= 0 || lo + 1 >= n) return a;
    double b = *std::min_element(v.begin() + static_cast<std::ptrdiff_t>(lo) + 1, v.end());
    return a + frac * (b - a);
}

// Horn 1987: rotation and translation minimising sum |R p + t - q|^2 over pairs (p, q).
Mat4 horn(const double* P, const double* Q, std::size_t n) {
    double ca[3] = {0, 0, 0}, cb[3] = {0, 0, 0};
    for (std::size_t i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) {
            ca[k] += P[3 * i + k];
            cb[k] += Q[3 * i + k];
        }
    for (int k = 0; k < 3; ++k) {
        ca[k] /= static_cast<double>(n);
        cb[k] /= static_cast<double>(n);
    }
    double S[9] = {0};
    for (std::size_t i = 0; i < n; ++i)
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) S[a * 3 + b] += (P[3 * i + a] - ca[a]) * (Q[3 * i + b] - cb[b]);
    double xx = S[0], xy = S[1], xz = S[2], yx = S[3], yy = S[4], yz = S[5], zx = S[6], zy = S[7], zz = S[8];
    double N[16] = {xx + yy + zz, yz - zy,      zx - xz,       xy - yx,       yz - zy,  xx - yy - zz,
                    xy + yx,      zx + xz,      zx - xz,       xy + yx,       -xx + yy - zz, yz + zy,
                    xy - yx,      zx + xz,      yz + zy,       -xx - yy + zz};
    double w[4], V[16];
    jacobi(4, N, w, V);
    int best = static_cast<int>(std::max_element(w, w + 4) - w);
    double q0 = V[0 * 4 + best], qx = V[1 * 4 + best], qy = V[2 * 4 + best], qz = V[3 * 4 + best];
    double qn = std::sqrt(q0 * q0 + qx * qx + qy * qy + qz * qz);
    q0 /= qn, qx /= qn, qy /= qn, qz /= qn;
    double R[9] = {q0 * q0 + qx * qx - qy * qy - qz * qz, 2 * (qx * qy - q0 * qz), 2 * (qx * qz + q0 * qy),
                   2 * (qy * qx + q0 * qz), q0 * q0 - qx * qx + qy * qy - qz * qz, 2 * (qy * qz - q0 * qx),
                   2 * (qz * qx - q0 * qy), 2 * (qz * qy + q0 * qx), q0 * q0 - qx * qx - qy * qy + qz * qz};
    double t[3];
    for (int r = 0; r < 3; ++r) t[r] = cb[r] - (R[r * 3] * ca[0] + R[r * 3 + 1] * ca[1] + R[r * 3 + 2] * ca[2]);
    return from_rt(R, t[0], t[1], t[2]);
}

std::uint64_t pack(std::int64_t i, std::int64_t j, std::int64_t k) {
    return (static_cast<std::uint64_t>(i) << 42) | (static_cast<std::uint64_t>(j) << 21) | static_cast<std::uint64_t>(k);
}

// 3D Morton (Z-order) code of 21-bit cell coordinates: a cell of a grid 2^L times coarser is the code shifted right
// by 3L, and its points are contiguous in Morton order.
std::uint64_t spread(std::uint64_t x) {
    x &= 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffffULL;
    x = (x | x << 16) & 0x1f0000ff0000ffULL;
    x = (x | x << 8) & 0x100f00f00f00f00fULL;
    x = (x | x << 4) & 0x10c30c30c30c30c3ULL;
    x = (x | x << 2) & 0x1249249249249249ULL;
    return x;
}

std::uint64_t compact(std::uint64_t x) {
    x &= 0x1249249249249249ULL;
    x = (x ^ (x >> 2)) & 0x10c30c30c30c30c3ULL;
    x = (x ^ (x >> 4)) & 0x100f00f00f00f00fULL;
    x = (x ^ (x >> 8)) & 0x1f0000ff0000ffULL;
    x = (x ^ (x >> 16)) & 0x1f00000000ffffULL;
    x = (x ^ (x >> 32)) & 0x1fffffULL;
    return x;
}

std::uint64_t morton(std::int64_t i, std::int64_t j, std::int64_t k) {
    return spread(static_cast<std::uint64_t>(i)) | (spread(static_cast<std::uint64_t>(j)) << 1) |
           (spread(static_cast<std::uint64_t>(k)) << 2);
}

}  // namespace

// ---------------------------------------------------------------- transforms
Mat4 identity4() { return Mat4{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; }

Mat4 rigid_from_rotvec(double rx, double ry, double rz, double tx, double ty, double tz) {
    double R[9];
    rotvec_matrix(rx, ry, rz, R);
    return from_rt(R, tx, ty, tz);
}

Mat4 compose(const Mat4& a, const Mat4& b) {
    Mat4 c{};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            double s = 0;
            for (int k = 0; k < 4; ++k) s += a[i * 4 + k] * b[k * 4 + j];
            c[i * 4 + j] = s;
        }
    return c;
}

Mat4 inverse_rigid(const Mat4& t) {
    double R[9] = {t[0], t[4], t[8], t[1], t[5], t[9], t[2], t[6], t[10]};   // transpose
    double x = -(R[0] * t[3] + R[1] * t[7] + R[2] * t[11]);
    double y = -(R[3] * t[3] + R[4] * t[7] + R[5] * t[11]);
    double z = -(R[6] * t[3] + R[7] * t[7] + R[8] * t[11]);
    return from_rt(R, x, y, z);
}

double rotation_angle_deg(const Mat4& t) {
    double c = (t[0] + t[5] + t[10] - 1) / 2;
    double vx = t[9] - t[6], vy = t[2] - t[8], vz = t[4] - t[1];
    double s = std::sqrt(vx * vx + vy * vy + vz * vz) / 2;
    return std::atan2(s, c) * 180.0 / 3.14159265358979323846;
}

double translation_norm(const Mat4& t) { return std::sqrt(t[3] * t[3] + t[7] * t[7] + t[11] * t[11]); }

std::vector<double> transform_points(const Mat4& t, const std::vector<double>& points) {
    check_xyz(points, "transform_points");
    std::vector<double> out(points.size());
    for (std::size_t i = 0; i < points.size(); i += 3) apply(t, &points[i], &out[i]);
    return out;
}

std::vector<double> transform_normals(const Mat4& t, const std::vector<double>& normals) {
    check_xyz(normals, "transform_normals");
    Mat4 r = t;
    r[3] = r[7] = r[11] = 0;
    return transform_points(r, normals);
}

// ---------------------------------------------------------------- GridNN
GridNN::GridNN(std::vector<double> points, double cell) : pts_(std::move(points)) {
    check_xyz(pts_, "GridNN points");
    std::size_t n = size();
    if (n == 0) return;
    if (n >= (std::size_t{1} << 32)) throw std::invalid_argument("GridNN: too many points");
    double lo[3] = {kInf, kInf, kInf}, hi[3] = {-kInf, -kInf, -kInf};
    for (std::size_t i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], pts_[3 * i + k]);
            hi[k] = std::max(hi[k], pts_[3 * i + k]);
        }
    double e[3] = {hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]};
    double diag = std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2]);
    double h = cell;
    if (!(h > 0)) {
        double area = std::max({e[0] * e[1], e[0] * e[2], e[1] * e[2]});
        if (!(area > 0)) area = diag > 0 ? diag * diag : 1.0;
        h = 2.0 * std::sqrt(area / static_cast<double>(n));
    }
    double emax = std::max({e[0], e[1], e[2]});
    h = std::max(h, emax / static_cast<double>(kAxis / 2));   // cell coordinates fit 21 bits
    if (!(h > 0)) h = 1.0;
    ox_ = lo[0] - h;
    oy_ = lo[1] - h;
    oz_ = lo[2] - h;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> kv(n);
    for (std::size_t i = 0; i < n; ++i) {
        auto ci = static_cast<std::int64_t>(std::floor((pts_[3 * i] - ox_) / h));
        auto cj = static_cast<std::int64_t>(std::floor((pts_[3 * i + 1] - oy_) / h));
        auto ck = static_cast<std::int64_t>(std::floor((pts_[3 * i + 2] - oz_) / h));
        kv[i] = {morton(ci, cj, ck), static_cast<std::uint32_t>(i)};
    }
    std::sort(kv.begin(), kv.end());
    order_.resize(n);
    sorted_.resize(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
        order_[i] = kv[i].second;
        for (int k = 0; k < 3; ++k) sorted_[3 * i + k] = pts_[3 * static_cast<std::size_t>(kv[i].second) + k];
    }
    // level L: cells 2^L h, keys = Morton prefixes, start = offsets of their (contiguous) points in order_
    for (int lev = 0; lev < 21; ++lev) {
        Level L;
        L.h = h * std::ldexp(1.0, lev);
        int shift = 3 * lev;
        for (std::size_t i = 0; i < n; ++i) {
            std::uint64_t key = kv[i].first >> shift;
            if (i == 0 || key != (kv[i - 1].first >> shift)) {
                L.keys.push_back(key);
                L.start.push_back(static_cast<std::uint32_t>(i));
            }
        }
        L.start.push_back(static_cast<std::uint32_t>(n));
        bool top = L.keys.size() <= 64;
        levels_.push_back(std::move(L));
        if (top) break;
    }
    // open-addressing hash of the level-0 cells (load <= 1/2): the 27-cell block needs O(1) lookups
    const Level& L0 = levels_[0];
    hbits_ = 1;
    while ((std::size_t{1} << hbits_) < 2 * L0.keys.size()) ++hbits_;
    hkeys_.assign(std::size_t{1} << hbits_, kEmpty);
    hval_.assign(std::size_t{1} << hbits_, 0);
    std::size_t mask = (std::size_t{1} << hbits_) - 1;
    for (std::size_t c = 0; c < L0.keys.size(); ++c) {
        std::size_t s = static_cast<std::size_t>((L0.keys[c] * 0x9E3779B97F4A7C15ULL) >> (64 - hbits_));
        while (hkeys_[s] != kEmpty) s = (s + 1) & mask;
        hkeys_[s] = L0.keys[c];
        hval_[s] = static_cast<std::uint32_t>(c);
    }
}

long GridNN::cell0(std::uint64_t key) const {
    std::size_t mask = (std::size_t{1} << hbits_) - 1;
    std::size_t s = static_cast<std::size_t>((key * 0x9E3779B97F4A7C15ULL) >> (64 - hbits_));
    while (hkeys_[s] != kEmpty) {
        if (hkeys_[s] == key) return static_cast<long>(hval_[s]);
        s = (s + 1) & mask;
    }
    return -1;
}

double GridNN::bound2(const Level& L, std::uint64_t key, double x, double y, double z) const {
    double q[3] = {x - ox_, y - oy_, z - oz_};
    double lo[3] = {static_cast<double>(compact(key)) * L.h, static_cast<double>(compact(key >> 1)) * L.h,
                    static_cast<double>(compact(key >> 2)) * L.h};
    double s = 0;
    for (int a = 0; a < 3; ++a) {
        double d = std::max({0.0, lo[a] - q[a], q[a] - lo[a] - L.h});
        s += d * d;
    }
    return s;
}

void GridNN::scan(const Level& L, std::size_t c, double x, double y, double z, std::vector<std::pair<double, int>>& best,
                  std::size_t k, const std::int64_t* skip) const {
    const double h0 = levels_[0].h;
    for (std::uint32_t s = L.start[c]; s < L.start[c + 1]; ++s) {
        std::uint32_t t = order_[s];
        const double* p = &sorted_[3 * static_cast<std::size_t>(s)];   // contiguous per cell
        if (skip) {                               // the point's level-0 cell is in the 27-cell block: seen already
            auto ci = static_cast<std::int64_t>(std::floor((p[0] - ox_) / h0));
            auto cj = static_cast<std::int64_t>(std::floor((p[1] - oy_) / h0));
            auto ck = static_cast<std::int64_t>(std::floor((p[2] - oz_) / h0));
            if (std::abs(ci - skip[0]) <= 1 && std::abs(cj - skip[1]) <= 1 && std::abs(ck - skip[2]) <= 1) continue;
        }
        double dx = p[0] - x, dy = p[1] - y, dz = p[2] - z;
        double d2 = dx * dx + dy * dy + dz * dz;
        if (best.size() < k) {
            best.emplace_back(d2, static_cast<int>(t));
            std::push_heap(best.begin(), best.end());
        } else if (d2 < best.front().first) {
            std::pop_heap(best.begin(), best.end());
            best.back() = {d2, static_cast<int>(t)};
            std::push_heap(best.begin(), best.end());
        }
    }
}

bool GridNN::block(double x, double y, double z, std::vector<std::pair<double, int>>& best, std::size_t k) const {
    const Level& L = levels_[0];
    auto ci = static_cast<std::int64_t>(std::floor((x - ox_) / L.h));
    auto cj = static_cast<std::int64_t>(std::floor((y - oy_) / L.h));
    auto ck = static_cast<std::int64_t>(std::floor((z - oz_) / L.h));
    // occupied cells of the 3 x 3 x 3 block by increasing lower bound; a cell whose bound is not below the k-th
    // best so far cannot improve it
    std::pair<double, std::size_t> cells[27];
    int nc = 0;
    for (std::int64_t i = ci - 1; i <= ci + 1; ++i)
        for (std::int64_t j = cj - 1; j <= cj + 1; ++j)
            for (std::int64_t kk = ck - 1; kk <= ck + 1; ++kk) {
                if (i < 0 || j < 0 || kk < 0 || i >= kAxis || j >= kAxis || kk >= kAxis) continue;
                std::uint64_t key = morton(i, j, kk);
                long c = cell0(key);
                if (c < 0) continue;
                cells[nc++] = {bound2(L, key, x, y, z), static_cast<std::size_t>(c)};
            }
    std::sort(cells, cells + nc);
    for (int m = 0; m < nc; ++m) {
        if (best.size() == k && cells[m].first >= best.front().first) break;
        scan(L, cells[m].second, x, y, z, best, k, nullptr);
    }
    // exact when k were found within h: every point outside the block is farther than h along some axis
    return best.size() == k && best.front().first <= L.h * L.h;
}

void GridNN::descend(double x, double y, double z, std::vector<std::pair<double, int>>& best, std::size_t k) const {
    // Best-first search over the cells of every level, coarsest first (a linear octree: a level-L cell is the 8
    // level-(L - 1) cells below it, its points contiguous). A cell's box distance bounds its points, so the search
    // is exact. Cells of 16 points or fewer are scanned directly. Points of the 27-cell block were scanned (or
    // bounded out) by block() and are skipped.
    struct Node {
        double lb;
        int lev;
        std::size_t c;
        bool operator>(const Node& o) const { return lb > o.lb; }
    };
    thread_local std::vector<Node> heap;
    heap.clear();
    auto push = [](const Node& nd) {
        heap.push_back(nd);
        std::push_heap(heap.begin(), heap.end(), std::greater<Node>());
    };
    const double h0 = levels_[0].h;
    const std::int64_t q[3] = {static_cast<std::int64_t>(std::floor((x - ox_) / h0)),
                               static_cast<std::int64_t>(std::floor((y - oy_) / h0)),
                               static_cast<std::int64_t>(std::floor((z - oz_) / h0))};
    int top = levels() - 1;
    const Level& T = levels_.back();
    for (std::size_t c = 0; c < T.keys.size(); ++c) {
        double lb = bound2(T, T.keys[c], x, y, z);
        if (best.size() < k || lb < best.front().first) push({lb, top, c});
    }
    while (!heap.empty()) {
        std::pop_heap(heap.begin(), heap.end(), std::greater<Node>());
        Node nd = heap.back();
        heap.pop_back();
        if (best.size() == k && nd.lb >= best.front().first) break;
        const Level& L = levels_[static_cast<std::size_t>(nd.lev)];
        if (nd.lev == 0 || L.start[nd.c + 1] - L.start[nd.c] <= 16) {
            // the per-point block test is needed only when the cell's box meets the 27-cell block
            std::uint64_t key = L.keys[nd.c];
            std::int64_t c3[3] = {static_cast<std::int64_t>(compact(key)), static_cast<std::int64_t>(compact(key >> 1)),
                                  static_cast<std::int64_t>(compact(key >> 2))};
            bool meets = true;
            for (int a = 0; a < 3 && meets; ++a) {
                std::int64_t lo = c3[a] << nd.lev, hi = ((c3[a] + 1) << nd.lev) - 1;
                meets = hi >= q[a] - 1 && lo <= q[a] + 1;
            }
            scan(L, nd.c, x, y, z, best, k, meets ? q : nullptr);
            continue;
        }
        const Level& C = levels_[static_cast<std::size_t>(nd.lev - 1)];
        std::uint64_t first = L.keys[nd.c] << 3, last = first | 7;
        for (auto it = std::lower_bound(C.keys.begin(), C.keys.end(), first); it != C.keys.end() && *it <= last; ++it) {
            double lb = bound2(C, *it, x, y, z);
            if (best.size() < k || lb < best.front().first)
                push({lb, nd.lev - 1, static_cast<std::size_t>(it - C.keys.begin())});
        }
    }
}

NNHit GridNN::nearest(double x, double y, double z) const {
    NNHit out{-1, kInf};
    if (levels_.empty()) return out;
    std::vector<std::pair<double, int>> best;
    best.reserve(1);
    if (!block(x, y, z, best, 1)) descend(x, y, z, best, 1);
    if (!best.empty()) out = {best.front().second, best.front().first};
    return out;
}

std::vector<int> GridNN::knn(double x, double y, double z, int k) const {
    std::vector<int> out;
    if (k <= 0 || levels_.empty()) return out;
    std::size_t kk = std::min(static_cast<std::size_t>(k), size());
    std::vector<std::pair<double, int>> best;
    best.reserve(kk);
    if (!block(x, y, z, best, kk)) descend(x, y, z, best, kk);
    std::sort_heap(best.begin(), best.end());
    for (const auto& c : best) out.push_back(c.second);
    return out;
}

NNResult nearest_all(const GridNN& grid, const std::vector<double>& queries) {
    check_xyz(queries, "queries");
    std::size_t n = queries.size() / 3;
    NNResult r;
    r.index.assign(n, -1);
    r.distance.assign(n, kInf);
    parallel_for(n, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            NNHit h = grid.nearest(queries[3 * i], queries[3 * i + 1], queries[3 * i + 2]);
            r.index[i] = h.index;
            r.distance[i] = std::sqrt(h.d2);
        }
    });
    return r;
}

NNResult brute_force_nearest(const std::vector<double>& points, const std::vector<double>& queries) {
    check_xyz(points, "points");
    check_xyz(queries, "queries");
    std::size_t n = queries.size() / 3, m = points.size() / 3;
    NNResult r;
    r.index.assign(n, -1);
    r.distance.assign(n, kInf);
    parallel_for(n, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            double best = kInf;
            int bi = -1;
            for (std::size_t t = 0; t < m; ++t) {
                double dx = points[3 * t] - queries[3 * i], dy = points[3 * t + 1] - queries[3 * i + 1],
                       dz = points[3 * t + 2] - queries[3 * i + 2];
                double d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best) {
                    best = d2;
                    bi = static_cast<int>(t);
                }
            }
            r.index[i] = bi;
            r.distance[i] = std::sqrt(best);
        }
    });
    return r;
}

// ---------------------------------------------------------------- normals
std::vector<double> estimate_normals(const std::vector<double>& points, int k, const std::vector<double>& viewpoint) {
    check_xyz(points, "estimate_normals points");
    if (k < 3) throw std::invalid_argument("estimate_normals: k must be >= 3");
    if (!viewpoint.empty() && viewpoint.size() != 3)
        throw std::invalid_argument("estimate_normals: viewpoint must be empty or 3 values");
    std::size_t n = points.size() / 3;
    std::vector<double> N(points.size(), 0.0);
    if (n == 0) return N;
    GridNN g(points, 0.0);
    std::vector<int> nbr(n * static_cast<std::size_t>(k), -1);
    parallel_for(n, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            std::vector<int> idx = g.knn(points[3 * i], points[3 * i + 1], points[3 * i + 2], k);
            for (std::size_t j = 0; j < idx.size(); ++j) nbr[i * static_cast<std::size_t>(k) + j] = idx[j];
            double c[3] = {0, 0, 0};
            for (int t : idx)
                for (int a3 = 0; a3 < 3; ++a3) c[a3] += points[3 * static_cast<std::size_t>(t) + a3];
            double m = static_cast<double>(idx.size());
            for (double& v : c) v /= m;
            double C[9] = {0};
            for (int t : idx)
                for (int r = 0; r < 3; ++r)
                    for (int s = 0; s < 3; ++s)
                        C[r * 3 + s] += (points[3 * static_cast<std::size_t>(t) + r] - c[r]) *
                                        (points[3 * static_cast<std::size_t>(t) + s] - c[s]);
            double w[3], V[9];
            jacobi(3, C, w, V);
            int lo = static_cast<int>(std::min_element(w, w + 3) - w);
            double nx = V[0 * 3 + lo], ny = V[1 * 3 + lo], nz = V[2 * 3 + lo];
            double L = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (!(L > 0)) {
                nx = 0;
                ny = 0;
                nz = 1;
                L = 1;
            }
            N[3 * i] = nx / L, N[3 * i + 1] = ny / L, N[3 * i + 2] = nz / L;
        }
    });
    auto dot = [&](std::size_t i, std::size_t j) {
        return N[3 * i] * N[3 * j] + N[3 * i + 1] * N[3 * j + 1] + N[3 * i + 2] * N[3 * j + 2];
    };
    auto flip = [&](std::size_t i) {
        for (int a = 0; a < 3; ++a) N[3 * i + a] = -N[3 * i + a];
    };
    if (viewpoint.size() == 3) {
        for (std::size_t i = 0; i < n; ++i) {
            double s = 0;
            for (int a = 0; a < 3; ++a) s += N[3 * i + a] * (viewpoint[a] - points[3 * i + a]);
            if (s < 0) flip(i);
        }
        return N;
    }
    // Consistent orientation: Prim-style propagation over the k-neighbour graph, most parallel normals first
    // (weight 1 - |n_i . n_j|); each component's root is its highest point, its normal facing +z.
    std::vector<std::size_t> by_z(n);
    std::iota(by_z.begin(), by_z.end(), std::size_t{0});
    std::sort(by_z.begin(), by_z.end(), [&](std::size_t a, std::size_t b) { return points[3 * a + 2] > points[3 * b + 2]; });
    std::vector<char> done(n, 0);
    using Item = std::tuple<double, std::size_t, std::size_t>;   // weight, node, parent
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pq;
    for (std::size_t root : by_z) {
        if (done[root]) continue;
        if (N[3 * root + 2] < 0) flip(root);
        pq.emplace(0.0, root, root);
        while (!pq.empty()) {
            std::size_t j = std::get<1>(pq.top()), from = std::get<2>(pq.top());
            pq.pop();
            if (done[j]) continue;
            if (j != from && dot(j, from) < 0) flip(j);
            done[j] = 1;
            for (int t = 0; t < k; ++t) {
                int q = nbr[j * static_cast<std::size_t>(k) + t];
                if (q < 0 || done[static_cast<std::size_t>(q)]) continue;
                pq.emplace(1.0 - std::fabs(dot(j, static_cast<std::size_t>(q))), static_cast<std::size_t>(q), j);
            }
        }
    }
    return N;
}

std::vector<double> mesh_vertex_normals(const std::vector<double>& vertices, const std::vector<int>& triangles) {
    check_xyz(vertices, "mesh vertices");
    if (triangles.size() % 3 != 0) throw std::invalid_argument("mesh triangles: size must be a multiple of 3");
    std::size_t nv = vertices.size() / 3;
    std::vector<double> N(vertices.size(), 0.0);
    for (std::size_t f = 0; f < triangles.size(); f += 3) {
        int a = triangles[f], b = triangles[f + 1], c = triangles[f + 2];
        if (a < 0 || b < 0 || c < 0 || static_cast<std::size_t>(a) >= nv || static_cast<std::size_t>(b) >= nv ||
            static_cast<std::size_t>(c) >= nv)
            throw std::invalid_argument("mesh triangles: index out of range");
        const double* A = &vertices[3 * static_cast<std::size_t>(a)];
        const double* B = &vertices[3 * static_cast<std::size_t>(b)];
        const double* C = &vertices[3 * static_cast<std::size_t>(c)];
        double u[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]}, v[3] = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
        double x[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
        for (int id : {a, b, c})
            for (int k = 0; k < 3; ++k) N[3 * static_cast<std::size_t>(id) + k] += x[k];   // area weighted
    }
    for (std::size_t i = 0; i < nv; ++i) {
        double L = std::sqrt(N[3 * i] * N[3 * i] + N[3 * i + 1] * N[3 * i + 1] + N[3 * i + 2] * N[3 * i + 2]);
        if (L > 0)
            for (int k = 0; k < 3; ++k) N[3 * i + k] /= L;
    }
    return N;
}

std::vector<double> voxel_downsample(const std::vector<double>& points, double voxel) {
    check_xyz(points, "voxel_downsample points");
    std::size_t n = points.size() / 3;
    if (!(voxel > 0) || n == 0) return points;
    double lo[3] = {kInf, kInf, kInf};
    for (std::size_t i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) lo[k] = std::min(lo[k], points[3 * i + k]);
    std::vector<std::pair<std::uint64_t, std::uint32_t>> kv(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::int64_t c[3];
        for (int k = 0; k < 3; ++k)
            c[k] = std::min<std::int64_t>(static_cast<std::int64_t>(std::floor((points[3 * i + k] - lo[k]) / voxel)),
                                          kAxis - 1);
        kv[i] = {pack(c[0], c[1], c[2]), static_cast<std::uint32_t>(i)};
    }
    std::sort(kv.begin(), kv.end());
    std::vector<double> out;
    for (std::size_t a = 0; a < n;) {
        std::size_t b = a;
        double s[3] = {0, 0, 0};
        while (b < n && kv[b].first == kv[a].first) {
            for (int k = 0; k < 3; ++k) s[k] += points[3 * kv[b].second + k];
            ++b;
        }
        for (double v : s) out.push_back(v / static_cast<double>(b - a));
        a = b;
    }
    return out;
}

std::vector<double> median_center(const std::vector<double>& points) {
    check_xyz(points, "median_center points");
    std::size_t n = points.size() / 3;
    if (n == 0) throw std::invalid_argument("median_center: no points");
    std::vector<double> buf(n), out(3);
    for (int k = 0; k < 3; ++k) {
        for (std::size_t i = 0; i < n; ++i) buf[i] = points[3 * i + k];
        std::sort(buf.begin(), buf.end());
        out[k] = n % 2 ? buf[n / 2] : 0.5 * (buf[n / 2 - 1] + buf[n / 2]);
    }
    return out;
}

// ---------------------------------------------------------------- distances and statistics
SurfaceDistances surface_distances(const std::vector<double>& points, const GridNN& target,
                                   const std::vector<double>& target_normals, bool plane) {
    if (target_normals.size() != target.points().size())
        throw std::invalid_argument("surface_distances: target normals must match the target points");
    if (target.size() == 0) throw std::invalid_argument("surface_distances: empty target");
    NNResult nn = nearest_all(target, points);
    std::size_t n = points.size() / 3;
    SurfaceDistances r;
    r.signed_distance.resize(n);
    r.unsigned_distance.resize(n);
    r.index = nn.index;
    const auto& B = target.points();
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t j = static_cast<std::size_t>(nn.index[i]);
        double s = 0;
        for (int k = 0; k < 3; ++k) s += (points[3 * i + k] - B[3 * j + k]) * target_normals[3 * j + k];
        double u = plane ? std::min(std::fabs(s), nn.distance[i]) : nn.distance[i];
        r.unsigned_distance[i] = u;
        r.signed_distance[i] = s > 0 ? u : (s < 0 ? -u : 0.0);
    }
    return r;
}

DeviationStats deviation_stats(const std::vector<double>& unsigned_distance, const std::vector<double>& signed_distance) {
    DeviationStats s;
    std::size_t n = unsigned_distance.size();
    s.n = static_cast<long>(n);
    if (n == 0) return s;
    double sum = 0, sq = 0, mx = -kInf;
    for (double u : unsigned_distance) {
        sum += u;
        sq += u * u;
        mx = std::max(mx, u);
    }
    s.max = mx;
    s.mean = sum / static_cast<double>(n);
    s.rms = std::sqrt(sq / static_cast<double>(n));
    std::vector<double> v(unsigned_distance);
    s.p95 = percentile(v, 95.0);
    s.p99 = percentile(v, 99.0);
    if (!signed_distance.empty()) {
        auto mm = std::minmax_element(signed_distance.begin(), signed_distance.end());
        s.max_above = std::max(*mm.second, 0.0);
        s.max_below = std::max(-*mm.first, 0.0);
    }
    return s;
}

HausdorffResult hausdorff(const std::vector<double>& a, const std::vector<double>& a_normals,
                          const std::vector<double>& b, const std::vector<double>& b_normals) {
    check_xyz(a, "hausdorff A");
    check_xyz(b, "hausdorff B");
    if (a.empty() || b.empty()) throw std::invalid_argument("hausdorff: empty point set");
    GridNN gb(b, 0.0), ga(a, 0.0);
    SurfaceDistances ab = surface_distances(a, gb, b_normals, true);
    SurfaceDistances ba = surface_distances(b, ga, a_normals, true);
    HausdorffResult r;
    r.signed_a_to_b = ab.signed_distance;
    r.signed_b_to_a = ba.signed_distance;
    for (double& v : r.signed_b_to_a) v = -v;
    r.a_to_b = deviation_stats(ab.unsigned_distance, r.signed_a_to_b);
    r.b_to_a = deviation_stats(ba.unsigned_distance, r.signed_b_to_a);
    r.hausdorff = std::max(r.a_to_b.max, r.b_to_a.max);
    return r;
}

// ---------------------------------------------------------------- ICP
namespace {

struct Scratch {
    std::vector<double> P, d2;
    std::vector<int> idx;
    std::vector<std::size_t> order;
};

// Pair the moved sample with the target, keep the closest (1 - trim) by distance. Returns the kept count.
std::size_t pair_up(const std::vector<double>& S, const Mat4& T, const GridNN& tg, double trim, Scratch& w) {
    std::size_t n = S.size() / 3;
    w.P.resize(S.size());
    w.idx.resize(n);
    w.d2.resize(n);
    w.order.resize(n);
    parallel_for(n, [&](std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            apply(T, &S[3 * i], &w.P[3 * i]);
            NNHit h = tg.nearest(w.P[3 * i], w.P[3 * i + 1], w.P[3 * i + 2]);
            w.idx[i] = h.index;
            w.d2[i] = h.d2;
        }
    });
    std::iota(w.order.begin(), w.order.end(), std::size_t{0});
    std::size_t keep = n;
    if (trim > 0) {
        keep = std::max<std::size_t>(std::min<std::size_t>(6, n),
                                     static_cast<std::size_t>(std::floor(static_cast<double>(n) * (1.0 - trim))));
        std::nth_element(w.order.begin(), w.order.begin() + static_cast<std::ptrdiff_t>(keep - 1), w.order.end(),
                         [&](std::size_t x, std::size_t y) { return w.d2[x] < w.d2[y]; });
    }
    return keep;
}

double residual(const Scratch& w, std::size_t i, const GridNN& tg, const std::vector<double>& tn, bool plane) {
    if (!plane) return std::sqrt(w.d2[i]);
    std::size_t j = static_cast<std::size_t>(w.idx[i]);
    const auto& B = tg.points();
    double r = 0;
    for (int k = 0; k < 3; ++k) r += (w.P[3 * i + k] - B[3 * j + k]) * tn[3 * j + k];
    return r;
}

double trimmed_rms(const std::vector<double>& S, const Mat4& T, const GridNN& tg, const std::vector<double>& tn,
                   double trim, bool plane, Scratch& w) {
    std::size_t keep = pair_up(S, T, tg, trim, w);
    double sse = 0;
    for (std::size_t k = 0; k < keep; ++k) {
        double r = residual(w, w.order[k], tg, tn, plane);
        sse += r * r;
    }
    return std::sqrt(sse / static_cast<double>(keep));
}

// One scale of trimmed ICP from T; appends to history, returns the transform.
Mat4 run_scale(const std::vector<double>& S, const GridNN& tg, const std::vector<double>& tn, Mat4 T,
               const IcpParams& p, double ttol, IcpResult& res, Scratch& w) {
    double prev = kInf;
    const auto& B = tg.points();
    for (int it = 0; it < p.max_iterations; ++it) {
        std::size_t keep = pair_up(S, T, tg, p.trim_fraction, w);
        res.pairs = static_cast<long>(keep);
        double c[3] = {0, 0, 0};
        for (std::size_t k = 0; k < keep; ++k)
            for (int a = 0; a < 3; ++a) c[a] += w.P[3 * w.order[k] + a];
        for (double& v : c) v /= static_cast<double>(keep);
        Mat4 dT;
        double rms;
        if (p.point_to_plane) {
            double A[36] = {0}, g[6] = {0}, sse = 0;
            for (std::size_t k = 0; k < keep; ++k) {
                std::size_t i = w.order[k], j = static_cast<std::size_t>(w.idx[i]);
                const double* nn = &tn[3 * j];
                double q[3] = {w.P[3 * i] - c[0], w.P[3 * i + 1] - c[1], w.P[3 * i + 2] - c[2]};
                double r = 0;
                for (int a = 0; a < 3; ++a) r += (w.P[3 * i + a] - B[3 * j + a]) * nn[a];
                double J[6] = {q[1] * nn[2] - q[2] * nn[1], q[2] * nn[0] - q[0] * nn[2], q[0] * nn[1] - q[1] * nn[0],
                               nn[0], nn[1], nn[2]};
                for (int a = 0; a < 6; ++a) {
                    g[a] += J[a] * r;
                    for (int b = 0; b < 6; ++b) A[a * 6 + b] += J[a] * J[b];
                }
                sse += r * r;
            }
            rms = std::sqrt(sse / static_cast<double>(keep));
            double ev[6], V[36];
            jacobi(6, A, ev, V);
            double wmax = *std::max_element(ev, ev + 6);
            double x[6] = {0};
            for (int e = 0; e < 6; ++e) {
                if (!(ev[e] > 1e-12 * wmax)) continue;          // unconstrained direction: no step (minimum norm)
                double vg = 0;
                for (int a = 0; a < 6; ++a) vg += V[a * 6 + e] * g[a];
                for (int a = 0; a < 6; ++a) x[a] -= vg / ev[e] * V[a * 6 + e];
            }
            double R[9];
            rotvec_matrix(x[0], x[1], x[2], R);
            double t[3];
            for (int r = 0; r < 3; ++r)          // rotate about the centroid c, then translate
                t[r] = c[r] + x[3 + r] - (R[r * 3] * c[0] + R[r * 3 + 1] * c[1] + R[r * 3 + 2] * c[2]);
            dT = from_rt(R, t[0], t[1], t[2]);
        } else {
            std::vector<double> Pk(3 * keep), Qk(3 * keep);
            double sse = 0;
            for (std::size_t k = 0; k < keep; ++k) {
                std::size_t i = w.order[k], j = static_cast<std::size_t>(w.idx[i]);
                for (int a = 0; a < 3; ++a) {
                    Pk[3 * k + a] = w.P[3 * i + a];
                    Qk[3 * k + a] = B[3 * j + a];
                }
                sse += w.d2[i];
            }
            rms = std::sqrt(sse / static_cast<double>(keep));
            dT = horn(Pk.data(), Qk.data(), keep);
        }
        T = compose(dT, T);
        res.history.push_back(rms);
        ++res.iterations;
        double cm[3];
        apply(dT, c, cm);
        double step = std::sqrt((cm[0] - c[0]) * (cm[0] - c[0]) + (cm[1] - c[1]) * (cm[1] - c[1]) +
                                (cm[2] - c[2]) * (cm[2] - c[2]));
        if ((step < ttol && rotation_angle_deg(dT) < p.rotation_tol_deg) || std::fabs(prev - rms) < 1e-3 * ttol) {
            res.converged = true;
            break;
        }
        res.converged = false;
        prev = rms;
    }
    return T;
}

}  // namespace

IcpResult icp(const std::vector<double>& source, const GridNN& target, const std::vector<double>& target_normals,
              const Mat4& initial, const IcpParams& p) {
    check_xyz(source, "icp source");
    if (source.size() < 9 || target.size() < 3) throw std::invalid_argument("icp: need >= 3 points in each cloud");
    if (p.point_to_plane && target_normals.size() != target.points().size())
        throw std::invalid_argument("icp: target normals must match the target points");
    if (p.trim_fraction < 0 || p.trim_fraction >= 1) throw std::invalid_argument("icp: trim_fraction must be in [0, 1)");
    if (p.max_iterations < 1) throw std::invalid_argument("icp: max_iterations must be >= 1");
    IcpResult res;
    const auto& tgt = target.points();
    double diag = bbox_diag(source, tgt);
    double ttol = p.translation_tol > 0 ? p.translation_tol : std::max(diag * 1e-6, 1e-12);
    // Unit check: rigid ICP recovers rotation and translation only, never a scale (mm scan against an m mesh).
    double sd = bbox_diag(source, {}), td = bbox_diag(tgt, {});
    if (sd > 0 && td > 0) {
        double ratio = std::max(sd, td) / std::min(sd, td);
        if (ratio > 5.0)
            res.diagnostics = "source extent " + std::to_string(sd) + " vs target extent " + std::to_string(td) +
                              ": rigid ICP cannot fix a scale difference; check the units. ";
    }
    Mat4 T = initial;
    if (p.prealign && is_identity(T)) {
        // Robust centre (median) and robust extent (5..95 % spread): one stray return cannot move them.
        std::vector<double> ss = stride_subsample(source, 50000), ts = stride_subsample(tgt, 50000);
        std::vector<double> sc = median_center(ss), tc = median_center(ts);
        double sh[3] = {tc[0] - sc[0], tc[1] - sc[1], tc[2] - sc[2]};
        double len = std::sqrt(sh[0] * sh[0] + sh[1] * sh[1] + sh[2] * sh[2]);
        double rd = robust_diag(ts);
        if (!(rd > 0)) rd = td;
        if (len > 0 && rd > 0 && len / rd > 0.5) {
            T = Mat4{1, 0, 0, sh[0], 0, 1, 0, sh[1], 0, 0, 1, sh[2], 0, 0, 0, 1};
            res.diagnostics += "clouds were " + std::to_string(len) + " apart; median-centre pre-alignment applied. ";
        }
    }
    std::vector<double> scales = p.multiscale ? std::vector<double>{diag / 60.0, diag / 200.0, 0.0}
                                              : std::vector<double>{0.0};
    Scratch w;
    std::vector<double> last;
    for (double v : scales) {
        std::vector<double> S = v > 0 ? voxel_downsample(source, v) : source;
        S = stride_subsample(S, static_cast<std::size_t>(std::max(p.max_points, 3)));
        if (S.size() < 18) continue;                         // fewer than 6 points at this scale
        T = run_scale(S, target, target_normals, T, p, ttol, res, w);
        last = std::move(S);
    }
    if (last.empty()) last = stride_subsample(source, static_cast<std::size_t>(std::max(p.max_points, 3)));
    res.rms_before = trimmed_rms(last, initial, target, target_normals, p.trim_fraction, p.point_to_plane, w);
    res.rms_after = trimmed_rms(last, T, target, target_normals, p.trim_fraction, p.point_to_plane, w);
    res.transform = T;
    res.translation = translation_norm(T);
    res.rotation_deg = rotation_angle_deg(T);
    return res;
}

namespace {

// Principal frame about a centre: columns = axes by decreasing variance, right handed. Points farther than 3x the
// median distance from the centre are left out (strays).
void pca_frame(const std::vector<double>& pts, const std::vector<double>& c, double F[9]) {
    std::size_t n = pts.size() / 3;
    std::vector<double> d(n);
    for (std::size_t i = 0; i < n; ++i) {
        double s = 0;
        for (int k = 0; k < 3; ++k) s += (pts[3 * i + k] - c[k]) * (pts[3 * i + k] - c[k]);
        d[i] = std::sqrt(s);
    }
    std::vector<double> dd(d);
    double med = percentile(dd, 50.0);
    double C[9] = {0};
    for (std::size_t i = 0; i < n; ++i) {
        if (d[i] > 3 * med && med > 0) continue;
        for (int r = 0; r < 3; ++r)
            for (int s = 0; s < 3; ++s) C[r * 3 + s] += (pts[3 * i + r] - c[r]) * (pts[3 * i + s] - c[s]);
    }
    double w[3], V[9];
    jacobi(3, C, w, V);
    int ord[3] = {0, 1, 2};
    std::sort(ord, ord + 3, [&](int a, int b) { return w[a] > w[b]; });
    for (int r = 0; r < 3; ++r)
        for (int col = 0; col < 3; ++col) F[r * 3 + col] = V[r * 3 + ord[col]];
    double det = F[0] * (F[4] * F[8] - F[5] * F[7]) - F[1] * (F[3] * F[8] - F[5] * F[6]) + F[2] * (F[3] * F[7] - F[4] * F[6]);
    if (det < 0)
        for (int r = 0; r < 3; ++r) F[r * 3 + 2] = -F[r * 3 + 2];
}

}  // namespace

CoarseResult coarse_align(const std::vector<double>& source, const GridNN& target,
                          const std::vector<double>& target_normals, int iterations, int samples) {
    check_xyz(source, "coarse_align source");
    if (source.size() < 9 || target.size() < 3) throw std::invalid_argument("coarse_align: need >= 3 points each");
    if (target_normals.size() != target.points().size())
        throw std::invalid_argument("coarse_align: target normals must match the target points");
    std::size_t ns = static_cast<std::size_t>(std::max(samples, 50));
    std::vector<double> S = stride_subsample(source, ns), Ts = stride_subsample(target.points(), ns);
    std::vector<double> cs = median_center(S), ct = median_center(Ts);
    double Fs[9], Ft[9];
    pca_frame(S, cs, Fs);
    pca_frame(Ts, ct, Ft);
    std::vector<Mat4> cands{identity4(),
                            Mat4{1, 0, 0, ct[0] - cs[0], 0, 1, 0, ct[1] - cs[1], 0, 0, 1, ct[2] - cs[2], 0, 0, 0, 1}};
    int perm[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (auto& pm : perm)
        for (int sg = 0; sg < 8; ++sg) {
            double P[9] = {0};
            for (int r = 0; r < 3; ++r) P[r * 3 + pm[r]] = (sg >> r) & 1 ? -1.0 : 1.0;
            double det = P[0] * (P[4] * P[8] - P[5] * P[7]) - P[1] * (P[3] * P[8] - P[5] * P[6]) +
                         P[2] * (P[3] * P[7] - P[4] * P[6]);
            if (det < 0) continue;
            double M[9], R[9];                    // R = Ft P Fs^T
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    double s = 0;
                    for (int k = 0; k < 3; ++k) s += Ft[r * 3 + k] * P[k * 3 + c];
                    M[r * 3 + c] = s;
                }
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) {
                    double s = 0;
                    for (int k = 0; k < 3; ++k) s += M[r * 3 + k] * Fs[c * 3 + k];
                    R[r * 3 + c] = s;
                }
            double t[3];
            for (int r = 0; r < 3; ++r) t[r] = ct[r] - (R[r * 3] * cs[0] + R[r * 3 + 1] * cs[1] + R[r * 3 + 2] * cs[2]);
            cands.push_back(from_rt(R, t[0], t[1], t[2]));
        }
    IcpParams p;
    p.max_iterations = std::max(iterations, 1);
    p.multiscale = false;
    p.prealign = false;
    p.max_points = static_cast<int>(ns);
    double ttol = std::max(bbox_diag(S, target.points()) * 1e-6, 1e-12);
    CoarseResult best;
    best.score = kInf;
    best.candidates = static_cast<int>(cands.size());
    // candidates are scored against a target sample of about 4x the source sample (same stride on the normals),
    // one candidate per thread
    std::vector<double> Tg = stride_subsample(target.points(), 4 * ns), Tn = stride_subsample(target_normals, 4 * ns);
    GridNN small(Tg, 0.0);
    std::vector<Mat4> refined(cands.size());
    std::vector<double> scores(cands.size(), kInf);
    parallel_for(cands.size(), [&](std::size_t a, std::size_t b) {
        Scratch w;
        for (std::size_t c = a; c < b; ++c) {
            IcpResult r;
            refined[c] = run_scale(S, small, Tn, cands[c], p, ttol, r, w);
            scores[c] = trimmed_rms(S, refined[c], small, Tn, 0.1, false, w);
        }
    }, 1);
    for (std::size_t c = 0; c < cands.size(); ++c)
        if (scores[c] < best.score) {
            best.score = scores[c];
            best.transform = refined[c];
            best.candidate = static_cast<int>(c);
        }
    return best;
}

Mat4 kabsch(const std::vector<double>& from, const std::vector<double>& to) {
    check_xyz(from, "kabsch from");
    check_xyz(to, "kabsch to");
    if (from.size() != to.size()) throw std::invalid_argument("kabsch: from and to must have the same length");
    std::size_t n = from.size() / 3;
    if (n < 3) throw std::invalid_argument("kabsch: need >= 3 point pairs");
    double c[3] = {0, 0, 0};
    for (std::size_t i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) c[k] += from[3 * i + k] / static_cast<double>(n);
    double C[9] = {0};
    for (std::size_t i = 0; i < n; ++i)
        for (int r = 0; r < 3; ++r)
            for (int s = 0; s < 3; ++s) C[r * 3 + s] += (from[3 * i + r] - c[r]) * (from[3 * i + s] - c[s]);
    double w[3], V[9];
    jacobi(3, C, w, V);
    std::sort(w, w + 3);
    if (!(w[1] > 1e-12 * w[2]))
        throw std::invalid_argument("kabsch: the points are collinear (or coincide); pick 3 points not on one line");
    return horn(from.data(), to.data(), n);
}

}  // namespace lithocam
