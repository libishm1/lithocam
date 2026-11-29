// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// See include/lithocam/kinematics.hpp. Each function below names the line of python/src/lithocam/studio/
// analytic_ik.py it transcribes; the order of the arithmetic follows that file so the two agree to rounding.
#include "lithocam/kinematics.hpp"

#include <cmath>
#include <limits>
#include <vector>

#include "parallel.hpp"

namespace lithocam {
namespace {

struct V3 {
    double x, y, z;
};
inline V3 v3(const double* a) { return {a[0], a[1], a[2]}; }
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double norm(V3 a) { return std::sqrt(dot(a, a)); }

struct M3 {
    double m[3][3];
};
inline M3 mul(const M3& a, const M3& b) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.m[i][j] = a.m[i][0] * b.m[0][j] + a.m[i][1] * b.m[1][j] + a.m[i][2] * b.m[2][j];
    return r;
}
inline M3 tr(const M3& a) {
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.m[i][j] = a.m[j][i];
    return r;
}
inline V3 mul(const M3& a, V3 v) {
    return {a.m[0][0] * v.x + a.m[0][1] * v.y + a.m[0][2] * v.z, a.m[1][0] * v.x + a.m[1][1] * v.y + a.m[1][2] * v.z,
            a.m[2][0] * v.x + a.m[2][1] * v.y + a.m[2][2] * v.z};
}
inline V3 mul_t(const M3& a, V3 v) {    // a^T v
    return {a.m[0][0] * v.x + a.m[1][0] * v.y + a.m[2][0] * v.z, a.m[0][1] * v.x + a.m[1][1] * v.y + a.m[2][1] * v.z,
            a.m[0][2] * v.x + a.m[1][2] * v.y + a.m[2][2] * v.z};
}
inline M3 rot_of(const double* T) {     // rotation of a row-major 4 x 4
    M3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) r.m[i][j] = T[4 * i + j];
    return r;
}
inline V3 trans_of(const double* T) { return {T[3], T[7], T[11]}; }

// A unit axis with its cross-product matrix K (w x v = K v) and K^2 (analytic_ik._Axis).
struct Axis {
    V3 w;
    M3 K, K2;
    explicit Axis(const double* a) : w(v3(a)) {
        K = {{{0.0, -w.z, w.y}, {w.z, 0.0, -w.x}, {-w.y, w.x, 0.0}}};
        K2 = mul(K, K);
    }
    M3 rotm(double th) const {             // I + s K + (1 - c) K^2
        const double s = std::sin(th), c = std::cos(th), oc = 1.0 - c;
        M3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = (i == j ? 1.0 : 0.0) + s * K.m[i][j] + oc * K2.m[i][j];
        return r;
    }
    V3 rotv(double th, V3 v) const {       // v c + (w x v) s + w (v.w)(1 - c)
        const double s = std::sin(th), c = std::cos(th);
        return v * c + cross(w, v) * s + w * (dot(v, w) * (1.0 - c));
    }
    V3 proj(V3 v) const { return v - w * dot(v, w); }
};

// _cos_sin: the two th with A cos th + B sin th = C, and whether they exist
struct Roots {
    double a, b;
    bool ok;
};
inline Roots cos_sin(double A, double B, double C, const PoeArm& arm) {
    const double R = std::hypot(A, B);
    const double x = C / R;
    const bool ok = (R > arm.singular) && (std::abs(x) <= 1.0 + arm.acos_tol);
    double xc = ok ? x : 0.0;
    xc = xc < -1.0 ? -1.0 : (xc > 1.0 ? 1.0 : xc);
    const double a = std::acos(xc);
    const double phi = std::atan2(B, A);
    return {phi + a, phi - a, ok};
}

// sp1: th with rot(w, th) u = v across w; sing = u has no component across w
inline double sp1(const Axis& ax, V3 u, V3 v, bool* sing, const PoeArm& arm) {
    const V3 up = ax.proj(u), vp = ax.proj(v);
    if (sing) *sing = dot(up, up) < arm.singular * arm.singular;
    return std::atan2(-dot(up, cross(ax.w, vp)), dot(up, vp));
}
// sp4: n . rot(w, th) u = d
inline Roots sp4(const Axis& ax, V3 u, V3 n, double d, const PoeArm& arm) {
    const V3 up = ax.proj(u);
    return cos_sin(dot(up, n), dot(cross(ax.w, up), n), d - dot(n, ax.w) * dot(u, ax.w), arm);
}
// sp3: |rot(w, th) u - v| = delta
inline Roots sp3(const Axis& ax, V3 u, V3 v, double delta, const PoeArm& arm) {
    const V3 up = ax.proj(u), vp = ax.proj(v);
    const double dz = dot(u, ax.w) - dot(v, ax.w);
    const double C = (dot(up, up) + dot(vp, vp) - (delta * delta - dz * dz)) / 2.0;
    return cos_sin(dot(up, vp), dot(cross(ax.w, up), vp), C, arm);
}

// numpy's remainder (the result takes the sign of the divisor), for _wrap
inline double py_remainder(double a, double b) {
    double mod = std::fmod(a, b);
    if (mod != 0.0) {
        if ((b < 0) != (mod < 0)) mod += b;
    } else {
        mod = std::copysign(0.0, b);
    }
    return mod;
}
constexpr double kPi = 3.14159265358979323846;
inline double wrap(double q) { return py_remainder(q + kPi, 2 * kPi) - kPi; }

struct Model {
    const PoeArm& arm;
    Axis ax[6];
    V3 p[6];
    M3 MR, MinvR;
    V3 Mt, Minvt;
    explicit Model(const PoeArm& a)
        : arm(a), ax{Axis(a.w[0]), Axis(a.w[1]), Axis(a.w[2]), Axis(a.w[3]), Axis(a.w[4]), Axis(a.w[5])} {
        for (int k = 0; k < 6; ++k) p[k] = v3(a.p[k]);
        MR = rot_of(a.M);
        Mt = trans_of(a.M);
        MinvR = rot_of(a.Minv);
        Minvt = trans_of(a.Minv);
    }

    // AnalyticIK.fk for one row: (R, t) of tool0
    void fk(const double* q, M3& R_out, V3& t_out) const {
        M3 R = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
        V3 t{0, 0, 0};
        for (int k = 0; k < 6; ++k) {
            const M3 Rk = ax[k].rotm(q[k]);
            const V3 tk = p[k] - mul(Rk, p[k]);
            t = t + mul(R, tk);
            R = mul(R, Rk);
        }
        R_out = mul(R, MR);
        t_out = mul(R, Mt) + t;
    }

    // _solve_opw for one pose: rows[code] (6 joints) and ok[code]
    void solve_opw(const double* T, const double* h, double rows[8][6], bool ok[8]) const {
        const M3 R = rot_of(T);
        const V3 t = trans_of(T);
        const V3 Wt = mul(R, v3(arm.W_tool)) + t;
        const M3 RT = mul(R, MinvR);
        const V3 n0 = ax[1].w, W = v3(arm.W), w5 = ax[5].w, w3 = ax[3].w, a6 = v3(arm.a6);
        const Roots r1 = sp4(ax[0], Wt - p[0], n0, dot(n0, W - p[0]), arm);
        for (int s = 0; s < 2; ++s) {
            const double q1 = -(s == 0 ? r1.a : r1.b);
            const V3 Pp = p[0] + ax[0].rotv(-q1, Wt - p[0]);
            const Roots r3 = sp3(ax[2], W - p[2], p[1] - p[2], norm(Pp - p[1]), arm);
            for (int e = 0; e < 2; ++e) {
                const double q3 = e == 0 ? r3.a : r3.b;
                const double q2 = sp1(ax[1], (p[2] - p[1]) + ax[2].rotv(q3, W - p[2]), Pp - p[1], nullptr, arm);
                const M3 Rw = mul(tr(mul(mul(ax[0].rotm(q1), ax[1].rotm(q2)), ax[2].rotm(q3))), RT);
                const V3 v = mul(Rw, w5);
                const Roots r5 = sp4(ax[4], w5, w3, dot(v, w3), arm);
                for (int i = 0; i < 2; ++i) {
                    double q5 = i == 0 ? r5.a : r5.b;
                    bool sing = false;
                    double q4 = sp1(ax[3], ax[4].rotv(q5, w5), v, &sing, arm);
                    if (sing) q4 = h[3];
                    const M3 R4 = ax[3].rotm(q4);
                    q5 = sp1(ax[4], w5, mul_t(R4, v), nullptr, arm);
                    const M3 R6 = mul(tr(mul(R4, ax[4].rotm(q5))), Rw);
                    const double q6 = sp1(ax[5], a6, mul(R6, a6), nullptr, arm);
                    const int code = 4 * s + 2 * e + i;
                    double* r = rows[code];
                    r[0] = q1, r[1] = q2, r[2] = q3, r[3] = q4, r[4] = q5, r[5] = q6;
                    ok[code] = r1.ok && r3.ok && r5.ok;
                }
            }
        }
    }

    // _solve_ur for one pose
    void solve_ur(const double* T, const double* h, double rows[8][6], bool ok[8]) const {
        const M3 R = rot_of(T);
        const V3 t = trans_of(T);
        const V3 n0 = ax[1].w, w5 = ax[5].w, P45 = v3(arm.P45), a4 = v3(arm.a4);
        const V3 P56t = mul(R, v3(arm.P56_tool)) + t;
        const M3 TMR = mul(R, MinvR);
        const V3 TMt = mul(R, Minvt) + t;
        const Roots r1 = sp4(ax[0], P56t - p[0], n0, dot(n0, v3(arm.P56) - p[0]), arm);
        for (int s = 0; s < 2; ++s) {
            const double q1 = -(s == 0 ? r1.a : r1.b);
            const M3 Rw = mul(tr(ax[0].rotm(q1)), TMR);
            const V3 v = mul(Rw, w5);
            const Roots r5 = sp4(ax[4], w5, n0, dot(v, n0), arm);
            for (int wr = 0; wr < 2; ++wr) {
                double q5 = wr == 0 ? r5.a : r5.b;
                const V3 u6 = mul_t(Rw, n0);
                bool sing = false;
                double q6 = sp1(ax[5], u6, mul_t(ax[4].rotm(q5), n0), &sing, arm);
                if (sing) q6 = h[5];
                const M3 R6 = ax[5].rotm(q6);
                q5 = sp1(ax[4], mul(R6, u6), n0, nullptr, arm);
                const M3 R234 = mul(mul(Rw, tr(R6)), tr(ax[4].rotm(q5)));
                const V3 Y = p[5] + ax[5].rotv(-q6, P45 - p[5]);
                const V3 X1 = mul(TMR, Y) + TMt;
                const V3 X = p[0] + ax[0].rotv(-q1, X1 - p[0]);
                const Roots r3 = sp3(ax[2], P45 - p[2], p[1] - p[2], norm(X - p[1]), arm);
                for (int e = 0; e < 2; ++e) {
                    const double q3 = e == 0 ? r3.a : r3.b;
                    const double q2 =
                        sp1(ax[1], (p[2] - p[1]) + ax[2].rotv(q3, P45 - p[2]), X - p[1], nullptr, arm);
                    const M3 R4 = mul(tr(mul(ax[1].rotm(q2), ax[2].rotm(q3))), R234);
                    const double q4 = sp1(ax[3], a4, mul(R4, a4), nullptr, arm);
                    const int code = 4 * s + 2 * wr + e;
                    double* r = rows[code];
                    r[0] = q1, r[1] = q2, r[2] = q3, r[3] = q4, r[4] = q5, r[5] = q6;
                    ok[code] = r1.ok && r5.ok && r3.ok;
                }
            }
        }
    }

    // AnalyticIK.solve for one pose: wrap, finite check, FK verification
    void solve(const double* T, const double* h, double* Q, std::uint8_t* valid) const {
        double rows[8][6];
        bool ok[8];
        if (arm.kind == 0)
            solve_opw(T, h, rows, ok);
        else
            solve_ur(T, h, rows, ok);
        const M3 RTg = rot_of(T);
        const V3 tTg = trans_of(T);
        for (int c = 0; c < 8; ++c) {
            bool good = ok[c];
            for (int j = 0; j < 6; ++j) {
                rows[c][j] = wrap(rows[c][j]);
                good = good && std::isfinite(rows[c][j]);
            }
            double zero[6] = {0, 0, 0, 0, 0, 0};
            M3 FR;
            V3 Ft;
            fk(good ? rows[c] : zero, FR, Ft);
            const double dp = norm(Ft - tTg);
            double ss = 0.0;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    const double d = FR.m[i][j] - RTg.m[i][j];
                    ss += d * d;
                }
            const double dr = std::sqrt(ss);
            good = good && (dp < arm.verify_m) && (dr < arm.verify_rad);
            for (int j = 0; j < 6; ++j) Q[6 * c + j] = rows[c][j];
            valid[c] = good ? 1 : 0;
        }
    }
};

}  // namespace

void poe_fk(const PoeArm& arm, const double* Q, std::size_t n, double* T, int threads) {
    const Model mdl(arm);
    detail::parallel_blocks(n, threads, [&](std::size_t b, std::size_t e, int) {
        for (std::size_t i = b; i < e; ++i) {
            M3 R;
            V3 t;
            mdl.fk(Q + 6 * i, R, t);
            double* o = T + 16 * i;
            for (int r = 0; r < 3; ++r) {
                o[4 * r] = R.m[r][0], o[4 * r + 1] = R.m[r][1], o[4 * r + 2] = R.m[r][2];
            }
            o[3] = t.x, o[7] = t.y, o[11] = t.z;
            o[12] = 0.0, o[13] = 0.0, o[14] = 0.0, o[15] = 1.0;
        }
    });
}

void poe_ik(const PoeArm& arm, const double* T, std::size_t n, const double* hint, double* Q, std::uint8_t* valid,
            int threads) {
    const Model mdl(arm);
    static const double zeros[6] = {0, 0, 0, 0, 0, 0};
    detail::parallel_blocks(n, threads, [&](std::size_t b, std::size_t e, int) {
        for (std::size_t i = b; i < e; ++i)
            mdl.solve(T + 16 * i, hint ? hint + 6 * i : zeros, Q + 48 * i, valid + 8 * i);
    });
}

void tree_fk(const TreeLink* links, std::size_t nlinks, const double* Q, std::size_t n, std::size_t dof,
             const int* out, std::size_t nout, const double* frame, double scale, double* X, int threads) {
    // the rigid inverse of `frame` (3 x 4): X = frame^-1 F, translation (F_t - frame_t) turned by frame_R^T
    M3 PR = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    V3 Pt{0, 0, 0};
    if (frame) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) PR.m[i][j] = frame[4 * i + j];
        Pt = {frame[3], frame[7], frame[11]};
    }
    detail::parallel_blocks(n, threads, [&](std::size_t b, std::size_t e, int) {
        std::vector<M3> FR(nlinks);
        std::vector<V3> Ft(nlinks);
        for (std::size_t s = b; s < e; ++s) {
            const double* q = Q + dof * s;
            for (std::size_t i = 0; i < nlinks; ++i) {
                const TreeLink& L = links[i];
                M3 R;
                V3 t;
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) R.m[r][c] = L.origin[4 * r + c];
                }
                t = {L.origin[3], L.origin[7], L.origin[11]};
                if (L.type == 1 || L.type == 2) {
                    const double v = q[L.qi];
                    const V3 a = v3(L.axis);
                    if (L.type == 1) {                     // R * rot(a, v): Rodrigues
                        const double sv = std::sin(v), cv = std::cos(v), oc = 1.0 - cv;
                        M3 J;
                        J.m[0][0] = cv + a.x * a.x * oc, J.m[0][1] = a.x * a.y * oc - a.z * sv,
                        J.m[0][2] = a.x * a.z * oc + a.y * sv;
                        J.m[1][0] = a.y * a.x * oc + a.z * sv, J.m[1][1] = cv + a.y * a.y * oc,
                        J.m[1][2] = a.y * a.z * oc - a.x * sv;
                        J.m[2][0] = a.z * a.x * oc - a.y * sv, J.m[2][1] = a.z * a.y * oc + a.x * sv,
                        J.m[2][2] = cv + a.z * a.z * oc;
                        R = mul(R, J);
                    } else {                                // t + R a v
                        t = t + mul(R, a * v);
                    }
                }
                if (L.parent >= 0) {
                    const M3& PRl = FR[static_cast<std::size_t>(L.parent)];
                    Ft[i] = mul(PRl, t) + Ft[static_cast<std::size_t>(L.parent)];
                    FR[i] = mul(PRl, R);
                } else {
                    FR[i] = R;
                    Ft[i] = t;
                }
            }
            for (std::size_t k = 0; k < nout; ++k) {
                const std::size_t i = static_cast<std::size_t>(out[k]);
                const M3 XR = mul(tr(PR), FR[i]);
                const V3 Xt = mul_t(PR, Ft[i] - Pt) * scale;
                double* o = X + 12 * (s * nout + k);
                for (int r = 0; r < 3; ++r) {
                    o[4 * r] = XR.m[r][0], o[4 * r + 1] = XR.m[r][1], o[4 * r + 2] = XR.m[r][2];
                }
                o[3] = Xt.x, o[7] = Xt.y, o[11] = Xt.z;
            }
        }
    });
}

}  // namespace lithocam
