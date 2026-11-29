// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Least squares conformal map, property tests with seeded random cases (mm, m and quarry scales):
//   the sparse CG least-squares solver equals a dense normal-equation solve;
//   a planar mesh, placed anywhere in 3D, maps isometrically up to a similarity (angle distortion 1, area ratio 1);
//   a developable cylinder strip maps with angle distortion 1 and area ratio 1 (it unrolls);
//   random rigid motions of a curved mesh give the same map up to a similarity (same pins);
//   a curved cap maps with no reversed triangle and its distortion is reported;
//   far pins are on the boundary; bad input (disconnected mesh, equal pins, bad indices) is refused.
#include <cmath>
#include <complex>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "lithocam/lscm.hpp"

using namespace lithocam;

namespace {

constexpr double kPi = 3.14159265358979323846;
using C = std::complex<double>;

struct Mesh {
    std::vector<double> V;
    std::vector<int> F;
};

// (nx+1) x (ny+1) grid over [0, w] x [0, h]; interior points jittered by up to `jit` of a cell; z = f(x, y)
template <class Fn>
Mesh grid(int nx, int ny, double w, double h, double jit, lcheck::Gen& g, Fn f) {
    Mesh m;
    for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
            double x = w * i / nx, y = h * j / ny;
            if (i > 0 && i < nx && j > 0 && j < ny) {
                x += g.uniform(-jit, jit) * w / nx;
                y += g.uniform(-jit, jit) * h / ny;
            }
            m.V.insert(m.V.end(), {x, y, f(x, y)});
        }
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
            int a = j * (nx + 1) + i, b = a + 1, c = a + nx + 2, d = a + nx + 1;
            m.F.insert(m.F.end(), {a, b, c, a, c, d});
        }
    return m;
}

// random rotation (axis-angle) and translation applied to the vertices
std::vector<double> rigid(const std::vector<double>& V, lcheck::Gen& g, double shift) {
    double ax = g.uniform(-1, 1), ay = g.uniform(-1, 1), az = g.uniform(-1, 1);
    double n = std::sqrt(ax * ax + ay * ay + az * az);
    ax /= n;
    ay /= n;
    az /= n;
    double t = g.uniform(0, 2 * kPi), c = std::cos(t), s = std::sin(t), k = 1 - c;
    double R[9] = {c + ax * ax * k, ax * ay * k - az * s, ax * az * k + ay * s,
                   ay * ax * k + az * s, c + ay * ay * k, ay * az * k - ax * s,
                   az * ax * k - ay * s, az * ay * k + ax * s, c + az * az * k};
    double tx = g.uniform(-shift, shift), ty = g.uniform(-shift, shift), tz = g.uniform(-shift, shift);
    std::vector<double> out(V.size());
    for (std::size_t i = 0; i < V.size() / 3; ++i) {
        double x = V[3 * i], y = V[3 * i + 1], z = V[3 * i + 2];
        out[3 * i] = R[0] * x + R[1] * y + R[2] * z + tx;
        out[3 * i + 1] = R[3] * x + R[4] * y + R[5] * z + ty;
        out[3 * i + 2] = R[6] * x + R[7] * y + R[8] * z + tz;
    }
    return out;
}

// RMS residual of the best similarity w = a z + b taking points z to points w, relative to the spread of w
double similarity_residual(const std::vector<double>& z2, const std::vector<double>& w2) {
    std::size_t n = z2.size() / 2;
    C mz = 0, mw = 0;
    for (std::size_t i = 0; i < n; ++i) {
        mz += C(z2[2 * i], z2[2 * i + 1]);
        mw += C(w2[2 * i], w2[2 * i + 1]);
    }
    mz /= double(n);
    mw /= double(n);
    C num = 0;
    double den = 0, spread = 0;
    for (std::size_t i = 0; i < n; ++i) {
        C z = C(z2[2 * i], z2[2 * i + 1]) - mz, w = C(w2[2 * i], w2[2 * i + 1]) - mw;
        num += w * std::conj(z);
        den += std::norm(z);
        spread += std::norm(w);
    }
    C a = num / den;
    double res = 0;
    for (std::size_t i = 0; i < n; ++i) {
        C z = C(z2[2 * i], z2[2 * i + 1]) - mz, w = C(w2[2 * i], w2[2 * i + 1]) - mw;
        res += std::norm(a * z - w);
    }
    return std::sqrt(res / spread);
}

std::string num(double v) { return std::to_string(v); }

void test_cg(lcheck::Gen& g, long& cases) {
    for (int rep = 0; rep < 30; ++rep, ++cases) {
        int rows = g.integer(8, 30), cols = g.integer(2, 7);
        std::vector<int> r, c;
        std::vector<double> v;
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                if (g.uniform(0, 1) < 0.5 || i == j % rows) {
                    r.push_back(i);
                    c.push_back(j);
                    v.push_back(g.uniform(-2, 2));
                }
        for (int j = 0; j < cols; ++j) {   // full column rank: a diagonal-dominant block
            r.push_back(j);
            c.push_back(j);
            v.push_back(5.0);
        }
        SparseMatrix A = sparse_from_triplets(rows, cols, r, c, v);
        std::vector<double> b(rows);
        for (double& x : b) x = g.uniform(-3, 3);
        // dense normal equations by Gaussian elimination
        std::vector<double> M(cols * cols, 0.0), y(cols, 0.0);
        std::vector<double> dense(rows * cols, 0.0);
        for (int i = 0; i < rows; ++i)
            for (int k = A.row_start[i]; k < A.row_start[i + 1]; ++k) dense[i * cols + A.col[k]] = A.val[k];
        for (int p = 0; p < cols; ++p) {
            for (int q = 0; q < cols; ++q)
                for (int i = 0; i < rows; ++i) M[p * cols + q] += dense[i * cols + p] * dense[i * cols + q];
            for (int i = 0; i < rows; ++i) y[p] += dense[i * cols + p] * b[i];
        }
        for (int p = 0; p < cols; ++p)
            for (int q = p + 1; q < cols; ++q) {
                double f = M[q * cols + p] / M[p * cols + p];
                for (int k = p; k < cols; ++k) M[q * cols + k] -= f * M[p * cols + k];
                y[q] -= f * y[p];
            }
        std::vector<double> x(cols);
        for (int p = cols - 1; p >= 0; --p) {
            double s = y[p];
            for (int k = p + 1; k < cols; ++k) s -= M[p * cols + k] * x[k];
            x[p] = s / M[p * cols + p];
        }
        CgResult cg = least_squares_cg(A, b, {}, 1e-12, 0);
        double err = 0, mag = 0;
        for (int p = 0; p < cols; ++p) {
            err = std::max(err, std::abs(cg.x[p] - x[p]));
            mag = std::max(mag, std::abs(x[p]));
        }
        lcheck::expect(cg.converged && err <= 1e-8 * std::max(mag, 1.0), "cg equals dense normal equations",
                       "err " + num(err) + " iters " + std::to_string(cg.iterations));
    }
}

void test_planar(lcheck::Gen& g, long& cases) {
    for (double L : {1.0, 600.0, 20000.0})
        for (int rep = 0; rep < 6; ++rep, ++cases) {
            Mesh m = grid(g.integer(4, 14), g.integer(3, 12), L * g.uniform(0.5, 1.5), L * g.uniform(0.3, 1.0), 0.3, g,
                          [](double, double) { return 0.0; });
            std::vector<double> flat2;
            for (std::size_t i = 0; i < m.V.size() / 3; ++i) flat2.insert(flat2.end(), {m.V[3 * i], m.V[3 * i + 1]});
            std::vector<double> V = rigid(m.V, g, 5 * L);
            LscmResult r = lscm(V, m.F, -1, -1, true, 1e-12, 0);
            LscmDistortion d = lscm_distortion(V, m.F, r.uv);
            double res = similarity_residual(flat2, r.uv);
            lcheck::expect(r.converged, "planar converges", "iters " + std::to_string(r.iterations));
            lcheck::expect(d.angle_max < 1.0 + 1e-6, "planar angle distortion 1", num(d.angle_max));
            lcheck::expect(std::abs(d.area_min - 1.0) < 1e-6 && std::abs(d.area_max - 1.0) < 1e-6,
                           "planar area ratio 1", num(d.area_min) + " .. " + num(d.area_max));
            lcheck::expect(res < 1e-8, "planar map is a similarity of the plane", num(res));
            lcheck::expect(d.flipped == 0.0, "planar keeps orientation");
        }
}

void test_cylinder(lcheck::Gen& g, long& cases) {
    for (double L : {1.0, 400.0, 10000.0})
        for (int rep = 0; rep < 5; ++rep, ++cases) {
            double R = L * g.uniform(0.3, 1.0), span = g.uniform(0.6, 1.6 * kPi), H = L * g.uniform(0.5, 2.0);
            int na = g.integer(6, 30), nh = g.integer(2, 10);
            Mesh m;
            for (int j = 0; j <= nh; ++j)
                for (int i = 0; i <= na; ++i) {
                    double a = span * i / na;
                    m.V.insert(m.V.end(), {R * std::cos(a), R * std::sin(a), H * j / nh});
                }
            for (int j = 0; j < nh; ++j)
                for (int i = 0; i < na; ++i) {
                    int a = j * (na + 1) + i, b = a + 1, c = a + na + 2, d = a + na + 1;
                    m.F.insert(m.F.end(), {a, b, c, a, c, d});
                }
            std::vector<double> V = rigid(m.V, g, L);
            LscmResult r = lscm(V, m.F, -1, -1, true, 1e-12, 0);
            LscmDistortion d = lscm_distortion(V, m.F, r.uv);
            lcheck::expect(r.converged, "cylinder converges");
            lcheck::expect(d.angle_max < 1.0 + 1e-5, "cylinder strip angle distortion ~1", num(d.angle_max));
            lcheck::expect(std::abs(d.area_max - 1.0) < 1e-5 && std::abs(d.area_min - 1.0) < 1e-5,
                           "cylinder strip unrolls (area ratio 1)", num(d.area_min) + " .. " + num(d.area_max));
            lcheck::expect(d.flipped == 0.0, "cylinder keeps orientation");
        }
}

void test_rigid_invariance(lcheck::Gen& g, long& cases) {
    for (double L : {1.0, 600.0})
        for (int rep = 0; rep < 6; ++rep, ++cases) {
            // a relief-like patch: slopes up to about 45 degrees (LSCM does not promise injectivity on folded
            // surfaces, so the orientation property is checked where the surface is a height field of moderate slope)
            double A = L * g.uniform(0.02, 0.1), f1 = g.uniform(1, 2.5), f2 = g.uniform(1, 2.5);
            Mesh m = grid(g.integer(6, 14), g.integer(6, 14), L, L, 0.25, g, [&](double x, double y) {
                return A * std::sin(f1 * x / L * kPi) * std::cos(f2 * y / L * kPi);
            });
            std::vector<int> pins = lscm_far_pins(m.V, m.F);
            LscmResult r0 = lscm(m.V, m.F, pins[0], pins[1], true, 1e-12, 0);
            std::vector<double> V = rigid(m.V, g, 10 * L);
            LscmResult r1 = lscm(V, m.F, pins[0], pins[1], true, 1e-12, 0);
            double res = similarity_residual(r0.uv, r1.uv);
            lcheck::expect(r0.converged && r1.converged, "curved converges");
            lcheck::expect(res < 1e-7, "rigid motion gives the same map up to a similarity", num(res));
            LscmDistortion d = lscm_distortion(V, m.F, r1.uv);
            lcheck::expect(d.flipped == 0.0, "curved patch keeps orientation", num(d.flipped));
            lcheck::expect(d.angle_mean >= 1.0 && d.angle_mean < 1.5, "curved patch mean angle distortion bounded",
                           num(d.angle_mean));
        }
}

void test_pins_and_errors(lcheck::Gen& g, long& cases) {
    Mesh m = grid(5, 4, 10, 8, 0.2, g, [](double, double) { return 0.0; });
    std::vector<int> p = lscm_far_pins(m.V, m.F);
    ++cases;
    auto on_boundary = [&](int i) {
        double x = m.V[3 * i], y = m.V[3 * i + 1];
        return x < 1e-9 || y < 1e-9 || x > 10 - 1e-9 || y > 8 - 1e-9;
    };
    lcheck::expect(on_boundary(p[0]) && on_boundary(p[1]), "far pins on the boundary");
    double dx = m.V[3 * p[0]] - m.V[3 * p[1]], dy = m.V[3 * p[0] + 1] - m.V[3 * p[1] + 1];
    lcheck::expect(std::hypot(dx, dy) > 12.0, "far pins are far apart", num(std::hypot(dx, dy)));
    auto throws = [&](auto fn, const char* what) {
        ++cases;
        bool ok = false;
        try {
            fn();
        } catch (const std::invalid_argument&) {
            ok = true;
        }
        lcheck::expect(ok, what);
    };
    Mesh two = m;
    int off = static_cast<int>(two.V.size() / 3);
    for (double x : m.V) two.V.push_back(x + 100.0);
    for (int i : m.F) two.F.push_back(i + off);
    throws([&] { lscm(two.V, two.F, -1, -1, true, 1e-10, 0); }, "disconnected mesh refused");
    throws([&] { lscm(m.V, m.F, 3, 3, true, 1e-10, 0); }, "equal pins refused");
    throws([&] { lscm(m.V, {0, 1, 99}, -1, -1, true, 1e-10, 0); }, "bad index refused");
    throws([&] { lscm({0, 0, 0, 1, 0, 0}, {0, 1, 0}, -1, -1, true, 1e-10, 0); }, "too few vertices refused");
}

}  // namespace

int main() {
    lcheck::Gen g(20261114);
    long cases = 0;
    test_cg(g, cases);
    test_planar(g, cases);
    test_cylinder(g, cases);
    test_rigid_invariance(g, cases);
    test_pins_and_errors(g, cases);
    return lcheck::finish("lscm", cases);
}
