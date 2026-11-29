// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
// Least squares conformal map with a CSR sparse matrix and conjugate gradients (see lithocam/lscm.hpp).
#include "lithocam/lscm.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace lithocam {

namespace {

using V3 = std::array<double, 3>;

V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 cross(const V3& a, const V3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double norm(const V3& a) { return std::sqrt(dot(a, a)); }
V3 scale(const V3& a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }

V3 vert(const std::vector<double>& v, int i) { return {v[3 * i], v[3 * i + 1], v[3 * i + 2]}; }

double dotv(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

void check_mesh(const std::vector<double>& V, const std::vector<int>& F) {
    if (V.size() % 3 != 0) throw std::invalid_argument("lscm: vertex array size is not a multiple of 3");
    if (F.size() % 3 != 0) throw std::invalid_argument("lscm: triangle array size is not a multiple of 3");
    const int n = static_cast<int>(V.size() / 3);
    if (n < 3) throw std::invalid_argument("lscm: fewer than 3 vertices");
    if (F.empty()) throw std::invalid_argument("lscm: no triangle");
    for (int i : F)
        if (i < 0 || i >= n) throw std::invalid_argument("lscm: triangle index " + std::to_string(i) + " out of range");
    for (double x : V)
        if (!std::isfinite(x)) throw std::invalid_argument("lscm: non-finite vertex coordinate");
}

// Local orthonormal layout of triangle t: x[k], y[k] (vertex 0 at the origin, vertex 1 on +x) and twice its area.
struct Layout {
    double x[3], y[3];
    double a2;   // twice the area
    bool ok;
};

Layout layout(const std::vector<double>& V, const std::vector<int>& F, std::size_t t) {
    Layout L{};
    V3 p0 = vert(V, F[3 * t]), p1 = vert(V, F[3 * t + 1]), p2 = vert(V, F[3 * t + 2]);
    V3 e1 = sub(p1, p0), e2 = sub(p2, p0);
    V3 n = cross(e1, e2);
    double l1 = norm(e1), nn = norm(n);
    double big = std::max({dot(e1, e1), dot(e2, e2), dot(sub(p2, p1), sub(p2, p1))});
    L.a2 = nn;
    L.ok = l1 > 0.0 && nn > 1e-12 * big && big > 0.0;
    if (!L.ok) return L;
    V3 ex = scale(e1, 1.0 / l1);
    V3 ey = cross(scale(n, 1.0 / nn), ex);
    L.x[0] = 0.0;
    L.y[0] = 0.0;
    L.x[1] = l1;
    L.y[1] = 0.0;
    L.x[2] = dot(e2, ex);
    L.y[2] = dot(e2, ey);
    return L;
}

int find(std::vector<int>& p, int i) {
    while (p[i] != i) {
        p[i] = p[p[i]];
        i = p[i];
    }
    return i;
}

}  // namespace

SparseMatrix sparse_from_triplets(int rows, int cols, const std::vector<int>& r, const std::vector<int>& c,
                                  const std::vector<double>& v) {
    if (rows < 0 || cols < 0) throw std::invalid_argument("sparse: negative size");
    if (r.size() != c.size() || r.size() != v.size()) throw std::invalid_argument("sparse: triplet sizes differ");
    std::vector<std::size_t> order(r.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    for (std::size_t k = 0; k < r.size(); ++k)
        if (r[k] < 0 || r[k] >= rows || c[k] < 0 || c[k] >= cols)
            throw std::invalid_argument("sparse: triplet index out of range");
    std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
        return r[a] != r[b] ? r[a] < r[b] : c[a] < c[b];
    });
    SparseMatrix m;
    m.rows = rows;
    m.cols = cols;
    m.row_start.assign(static_cast<std::size_t>(rows) + 1, 0);
    for (std::size_t q = 0; q < order.size(); ++q) {
        std::size_t k = order[q];
        if (!m.col.empty() && q > 0 && r[order[q - 1]] == r[k] && c[order[q - 1]] == c[k]) {
            m.val.back() += v[k];
            continue;
        }
        m.col.push_back(c[k]);
        m.val.push_back(v[k]);
        ++m.row_start[static_cast<std::size_t>(r[k]) + 1];
    }
    for (int i = 0; i < rows; ++i) m.row_start[i + 1] += m.row_start[i];
    return m;
}

std::vector<double> sparse_multiply(const SparseMatrix& a, const std::vector<double>& x) {
    if (static_cast<int>(x.size()) != a.cols) throw std::invalid_argument("sparse_multiply: size mismatch");
    std::vector<double> y(static_cast<std::size_t>(a.rows), 0.0);
    for (int i = 0; i < a.rows; ++i) {
        double s = 0.0;
        for (int k = a.row_start[i]; k < a.row_start[i + 1]; ++k) s += a.val[k] * x[a.col[k]];
        y[i] = s;
    }
    return y;
}

std::vector<double> sparse_multiply_transpose(const SparseMatrix& a, const std::vector<double>& y) {
    if (static_cast<int>(y.size()) != a.rows) throw std::invalid_argument("sparse_multiply_transpose: size mismatch");
    std::vector<double> x(static_cast<std::size_t>(a.cols), 0.0);
    for (int i = 0; i < a.rows; ++i)
        for (int k = a.row_start[i]; k < a.row_start[i + 1]; ++k) x[a.col[k]] += a.val[k] * y[i];
    return x;
}

CgResult least_squares_cg(const SparseMatrix& a, const std::vector<double>& b, const std::vector<double>& x0,
                          double tol, int max_iter) {
    if (static_cast<int>(b.size()) != a.rows) throw std::invalid_argument("least_squares_cg: b size mismatch");
    if (!x0.empty() && static_cast<int>(x0.size()) != a.cols)
        throw std::invalid_argument("least_squares_cg: x0 size mismatch");
    if (!(tol > 0.0)) tol = 1e-10;
    if (max_iter <= 0) max_iter = 4 * a.cols + 100;
    CgResult out;
    out.x = x0.empty() ? std::vector<double>(static_cast<std::size_t>(a.cols), 0.0) : x0;
    // Jacobi preconditioner: the diagonal of A^T A (column norms squared)
    std::vector<double> dinv(static_cast<std::size_t>(a.cols), 0.0);
    for (std::size_t k = 0; k < a.val.size(); ++k) dinv[a.col[k]] += a.val[k] * a.val[k];
    for (double& d : dinv) d = d > 0.0 ? 1.0 / d : 1.0;
    const std::vector<double> atb = sparse_multiply_transpose(a, b);
    const double nb = std::sqrt(dotv(atb, atb));
    auto true_residual = [&]() {
        std::vector<double> r = b;
        std::vector<double> ax = sparse_multiply(a, out.x);
        for (std::size_t i = 0; i < r.size(); ++i) r[i] -= ax[i];
        return sparse_multiply_transpose(a, r);
    };
    std::vector<double> r = true_residual();
    if (nb == 0.0) {
        out.residual = std::sqrt(dotv(r, r));
        out.converged = out.residual == 0.0;
        if (!out.converged) {   // b = 0 but x0 is not a solution: solve from zero, the minimiser is x = 0
            std::fill(out.x.begin(), out.x.end(), 0.0);
            out.residual = 0.0;
            out.converged = true;
        }
        return out;
    }
    std::vector<double> z(r.size()), p(r.size());
    for (std::size_t i = 0; i < r.size(); ++i) z[i] = dinv[i] * r[i];
    p = z;
    double rz = dotv(r, z);
    out.residual = std::sqrt(dotv(r, r)) / nb;
    if (out.residual <= tol) {
        out.converged = true;
        return out;
    }
    for (int it = 1; it <= max_iter; ++it) {
        std::vector<double> q = sparse_multiply(a, p);
        double qq = dotv(q, q);
        if (!(qq > 0.0)) break;
        double alpha = rz / qq;
        for (std::size_t i = 0; i < p.size(); ++i) out.x[i] += alpha * p[i];
        if (it % 200 == 0) {
            r = true_residual();   // against drift of the recurrence
        } else {
            std::vector<double> atq = sparse_multiply_transpose(a, q);
            for (std::size_t i = 0; i < r.size(); ++i) r[i] -= alpha * atq[i];
        }
        out.iterations = it;
        out.residual = std::sqrt(dotv(r, r)) / nb;
        if (out.residual <= tol) {
            r = true_residual();
            out.residual = std::sqrt(dotv(r, r)) / nb;
            if (out.residual <= tol * 10.0) {
                out.converged = true;
                return out;
            }
        }
        for (std::size_t i = 0; i < r.size(); ++i) z[i] = dinv[i] * r[i];
        double rz2 = dotv(r, z);
        double beta = rz2 / rz;
        rz = rz2;
        for (std::size_t i = 0; i < p.size(); ++i) p[i] = z[i] + beta * p[i];
    }
    return out;
}

std::vector<int> lscm_far_pins(const std::vector<double>& V, const std::vector<int>& F) {
    check_mesh(V, F);
    const int n = static_cast<int>(V.size() / 3);
    std::map<std::pair<int, int>, int> edges;
    std::vector<char> used(static_cast<std::size_t>(n), 0);
    for (std::size_t t = 0; t < F.size() / 3; ++t)
        for (int k = 0; k < 3; ++k) {
            int a = F[3 * t + k], b = F[3 * t + (k + 1) % 3];
            used[a] = 1;
            ++edges[{std::min(a, b), std::max(a, b)}];
        }
    std::vector<char> cand(static_cast<std::size_t>(n), 0);
    bool any = false;
    for (const auto& e : edges)
        if (e.second == 1) {
            cand[e.first.first] = cand[e.first.second] = 1;
            any = true;
        }
    if (!any) cand = used;
    int start = -1;
    for (int i = 0; i < n && start < 0; ++i)
        if (cand[i]) start = i;
    auto farthest = [&](int from) {
        V3 p = vert(V, from);
        int best = from;
        double bd = -1.0;
        for (int i = 0; i < n; ++i) {
            if (!cand[i]) continue;
            V3 d = sub(vert(V, i), p);
            double dd = dot(d, d);
            if (dd > bd) {
                bd = dd;
                best = i;
            }
        }
        return best;
    };
    int a = farthest(start);
    int b = farthest(a);
    if (a == b) throw std::invalid_argument("lscm: all candidate pin vertices coincide");
    return {a, b};
}

LscmResult lscm(const std::vector<double>& V, const std::vector<int>& F, int pin_a, int pin_b, bool normalise,
                double tol, int max_iter) {
    check_mesh(V, F);
    const int n = static_cast<int>(V.size() / 3);
    const std::size_t nt = F.size() / 3;
    if (pin_a < 0 || pin_b < 0) {
        std::vector<int> p = lscm_far_pins(V, F);
        pin_a = p[0];
        pin_b = p[1];
    }
    if (pin_a >= n || pin_b >= n) throw std::invalid_argument("lscm: pin index out of range");
    if (pin_a == pin_b) throw std::invalid_argument("lscm: the two pins must differ");
    const V3 pa = vert(V, pin_a), pb = vert(V, pin_b);
    const double d = norm(sub(pb, pa));
    if (!(d > 0.0)) throw std::invalid_argument("lscm: the two pins are at the same point");

    // connectivity of the referenced vertices
    std::vector<int> parent(static_cast<std::size_t>(n));
    std::iota(parent.begin(), parent.end(), 0);
    std::vector<char> used(static_cast<std::size_t>(n), 0);
    for (std::size_t t = 0; t < nt; ++t)
        for (int k = 0; k < 3; ++k) {
            int a = F[3 * t + k], b = F[3 * t + (k + 1) % 3];
            used[a] = 1;
            parent[find(parent, a)] = find(parent, b);
        }
    if (!used[pin_a] || !used[pin_b]) throw std::invalid_argument("lscm: a pin is not on any triangle");
    int root = find(parent, pin_a);
    for (int i = 0; i < n; ++i)
        if (used[i] && find(parent, i) != root) throw std::invalid_argument("lscm: the mesh is not connected");

    // start: projection on the area-weighted best plane, by the similarity putting the pins at (0,0), (d,0)
    V3 nsum{0, 0, 0}, c{0, 0, 0};
    int cnt = 0;
    for (std::size_t t = 0; t < nt; ++t) {
        V3 p0 = vert(V, F[3 * t]), p1 = vert(V, F[3 * t + 1]), p2 = vert(V, F[3 * t + 2]);
        V3 nn = cross(sub(p1, p0), sub(p2, p0));
        nsum = {nsum[0] + nn[0], nsum[1] + nn[1], nsum[2] + nn[2]};
    }
    for (int i = 0; i < n; ++i)
        if (used[i]) {
            V3 p = vert(V, i);
            c = {c[0] + p[0], c[1] + p[1], c[2] + p[2]};
            ++cnt;
        }
    c = scale(c, 1.0 / cnt);
    double nl = norm(nsum);
    V3 nz = nl > 0.0 ? scale(nsum, 1.0 / nl) : V3{0, 0, 1};
    V3 tx = std::abs(nz[0]) < 0.9 ? V3{1, 0, 0} : V3{0, 1, 0};
    tx = sub(tx, scale(nz, dot(tx, nz)));
    tx = scale(tx, 1.0 / norm(tx));
    V3 ty = cross(nz, tx);
    std::vector<double> q(2 * static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        V3 p = sub(vert(V, i), c);
        q[2 * i] = dot(p, tx);
        q[2 * i + 1] = dot(p, ty);
    }
    // similarity z -> (z - qa) * s, s = d / (qb - qa) (complex)
    double qax = q[2 * pin_a], qay = q[2 * pin_a + 1];
    double dx = q[2 * pin_b] - qax, dy = q[2 * pin_b + 1] - qay;
    double den = dx * dx + dy * dy;
    double sr = den > 0.0 ? d * dx / den : 1.0, si = den > 0.0 ? -d * dy / den : 0.0;
    std::vector<double> uv0(2 * static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
        double zx = q[2 * i] - qax, zy = q[2 * i + 1] - qay;
        uv0[2 * i] = zx * sr - zy * si;
        uv0[2 * i + 1] = zx * si + zy * sr;
    }
    uv0[2 * pin_a] = 0.0;
    uv0[2 * pin_a + 1] = 0.0;
    uv0[2 * pin_b] = d;
    uv0[2 * pin_b + 1] = 0.0;

    // unknowns: u then v of every used, unpinned vertex
    std::vector<int> col_u(static_cast<std::size_t>(n), -1), col_v(static_cast<std::size_t>(n), -1);
    int m = 0;
    for (int i = 0; i < n; ++i)
        if (used[i] && i != pin_a && i != pin_b) col_u[i] = m++;
    for (int i = 0; i < n; ++i)
        if (col_u[i] >= 0) col_v[i] = m++;
    std::vector<int> tr, tc;
    std::vector<double> tv;
    std::vector<double> b;
    std::vector<int> fr, fc;   // full-system triplets for the energy
    std::vector<double> fv;
    int row = 0;
    for (std::size_t t = 0; t < nt; ++t) {
        Layout L = layout(V, F, t);
        if (!L.ok) continue;
        double w = 1.0 / std::sqrt(L.a2);
        double rhs0 = 0.0, rhs1 = 0.0;
        for (int k = 0; k < 3; ++k) {
            int j = F[3 * t + k];
            double ex = L.x[(k + 2) % 3] - L.x[(k + 1) % 3];
            double ey = L.y[(k + 2) % 3] - L.y[(k + 1) % 3];
            // row 0: sum ex u - ey v;  row 1: sum ey u + ex v   (real and imaginary part of sum W U)
            double cu0 = w * ex, cv0 = -w * ey, cu1 = w * ey, cv1 = w * ex;
            fr.insert(fr.end(), {row, row, row + 1, row + 1});
            fc.insert(fc.end(), {2 * j, 2 * j + 1, 2 * j, 2 * j + 1});
            fv.insert(fv.end(), {cu0, cv0, cu1, cv1});
            if (col_u[j] >= 0) {
                tr.insert(tr.end(), {row, row, row + 1, row + 1});
                tc.insert(tc.end(), {col_u[j], col_v[j], col_u[j], col_v[j]});
                tv.insert(tv.end(), {cu0, cv0, cu1, cv1});
            } else if (j == pin_a || j == pin_b) {
                double pu = uv0[2 * j], pv = uv0[2 * j + 1];
                rhs0 -= cu0 * pu + cv0 * pv;
                rhs1 -= cu1 * pu + cv1 * pv;
            }
        }
        b.push_back(rhs0);
        b.push_back(rhs1);
        row += 2;
    }
    if (row == 0) throw std::invalid_argument("lscm: every triangle is degenerate");
    SparseMatrix A = sparse_from_triplets(row, m, tr, tc, tv);
    std::vector<double> x0(static_cast<std::size_t>(m));
    for (int i = 0; i < n; ++i)
        if (col_u[i] >= 0) {
            x0[col_u[i]] = uv0[2 * i];
            x0[col_v[i]] = uv0[2 * i + 1];
        }
    LscmResult out;
    out.pin_a = pin_a;
    out.pin_b = pin_b;
    std::vector<double> uv = uv0;
    if (m > 0) {
        CgResult cg = least_squares_cg(A, b, x0, tol > 0.0 ? tol : 1e-10, max_iter);
        for (int i = 0; i < n; ++i)
            if (col_u[i] >= 0) {
                uv[2 * i] = cg.x[col_u[i]];
                uv[2 * i + 1] = cg.x[col_v[i]];
            }
        out.iterations = cg.iterations;
        out.residual = cg.residual;
        out.converged = cg.converged;
    } else {
        out.converged = true;
    }
    SparseMatrix Af = sparse_from_triplets(row, 2 * n, fr, fc, fv);
    std::vector<double> e = sparse_multiply(Af, uv);
    out.energy = dotv(e, e);
    if (normalise) {
        double a3 = 0.0, auv = 0.0, cx = 0.0, cy = 0.0;
        for (std::size_t t = 0; t < nt; ++t) {
            Layout L = layout(V, F, t);
            if (!L.ok) continue;
            int i0 = F[3 * t], i1 = F[3 * t + 1], i2 = F[3 * t + 2];
            double ar = 0.5 * std::abs((uv[2 * i1] - uv[2 * i0]) * (uv[2 * i2 + 1] - uv[2 * i0 + 1]) -
                                       (uv[2 * i2] - uv[2 * i0]) * (uv[2 * i1 + 1] - uv[2 * i0 + 1]));
            a3 += 0.5 * L.a2;
            auv += ar;
            cx += ar * (uv[2 * i0] + uv[2 * i1] + uv[2 * i2]) / 3.0;
            cy += ar * (uv[2 * i0 + 1] + uv[2 * i1 + 1] + uv[2 * i2 + 1]) / 3.0;
        }
        if (auv > 0.0) {
            cx /= auv;
            cy /= auv;
            double s = std::sqrt(a3 / auv);
            for (int i = 0; i < n; ++i) {
                uv[2 * i] = (uv[2 * i] - cx) * s;
                uv[2 * i + 1] = (uv[2 * i + 1] - cy) * s;
            }
        }
    }
    out.uv = std::move(uv);
    return out;
}

LscmDistortion lscm_distortion(const std::vector<double>& V, const std::vector<int>& F, const std::vector<double>& uv) {
    check_mesh(V, F);
    if (uv.size() != 2 * (V.size() / 3)) throw std::invalid_argument("lscm_distortion: uv needs 2 values per vertex");
    const std::size_t nt = F.size() / 3;
    LscmDistortion D;
    D.angle.assign(nt, 1.0);
    D.area.assign(nt, 0.0);
    double wsum = 0.0, asum = 0.0;
    bool first = true;
    D.angle_max = 1.0;
    for (std::size_t t = 0; t < nt; ++t) {
        Layout L = layout(V, F, t);
        if (!L.ok) continue;
        int i[3] = {F[3 * t], F[3 * t + 1], F[3 * t + 2]};
        // X = [x1-x0, x2-x0; y1-y0, y2-y0], U = [u1-u0, u2-u0; v1-v0, v2-v0], J = U X^-1
        double x1 = L.x[1], x2 = L.x[2], y1 = L.y[1], y2 = L.y[2];   // x0 = y0 = 0
        double det = x1 * y2 - x2 * y1;
        double u1 = uv[2 * i[1]] - uv[2 * i[0]], u2 = uv[2 * i[2]] - uv[2 * i[0]];
        double v1 = uv[2 * i[1] + 1] - uv[2 * i[0] + 1], v2 = uv[2 * i[2] + 1] - uv[2 * i[0] + 1];
        // X^-1 = [y2, -x2; -y1, x1] / det
        double a = (u1 * y2 - u2 * y1) / det, b = (-u1 * x2 + u2 * x1) / det;
        double c = (v1 * y2 - v2 * y1) / det, d = (-v1 * x2 + v2 * x1) / det;
        double E = 0.5 * (a + d), Fq = 0.5 * (a - d), G = 0.5 * (c + b), H = 0.5 * (c - b);
        double Q = std::hypot(E, H), R = std::hypot(Fq, G);
        double s1 = Q + R, s2 = std::abs(Q - R);
        double jd = a * d - b * c;
        if (jd < 0.0) D.flipped += 1.0;
        double ang = s2 > 1e-15 * std::max(s1, 1e-300) ? s1 / s2 : 1e15;
        D.angle[t] = ang;
        D.area[t] = std::abs(jd);
        double w = 0.5 * L.a2;
        wsum += w * ang;
        asum += w;
        D.angle_max = std::max(D.angle_max, ang);
        if (first) {
            D.area_min = D.area_max = D.area[t];
            first = false;
        } else {
            D.area_min = std::min(D.area_min, D.area[t]);
            D.area_max = std::max(D.area_max, D.area[t]);
        }
    }
    D.angle_mean = asum > 0.0 ? wsum / asum : 1.0;
    return D;
}

}  // namespace lithocam
