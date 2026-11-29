# Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
"""Warp kernels of lithocam.gpu.kinematics (imported only when the GPU path runs).

A line-by-line float32 port of studio/analytic_ik.py: the same product-of-exponentials chain, the same Paden-Kahan
subproblems (sp1, sp3, sp4), the same branch codes (bit 2 shoulder, bit 1 elbow, bit 0 wrist for OPW; bit 2
shoulder, bit 1 wrist (axis 5), bit 0 elbow for UR) and the same recomputation of the wrist angle from the arc
tangent. One thread solves the 8 branches of one pose and verifies each by forward kinematics in float32."""
from __future__ import annotations

import math

import warp as wp

# forward only (no adjoint code: shorter compile); the kernels are not differentiated
wp.set_module_options({"enable_backward": False, "max_unroll": 1})   # no unrolled branch loops: 8x less code

TWO_PI = wp.constant(2.0 * math.pi)
PI = wp.constant(math.pi)


@wp.func
def rotm(w: wp.vec3, th: float):
    K = wp.skew(w)
    return wp.identity(n=3, dtype=float) + wp.sin(th) * K + (1.0 - wp.cos(th)) * (K @ K)


@wp.func
def rotv(w: wp.vec3, th: float, v: wp.vec3):
    s = wp.sin(th)
    c = wp.cos(th)
    return v * c + wp.cross(w, v) * s + w * (wp.dot(w, v) * (1.0 - c))


@wp.func
def proj(w: wp.vec3, v: wp.vec3):
    return v - w * wp.dot(v, w)


@wp.func
def cos_sin(A: float, B: float, C: float, sing: float, acos_tol: float):
    """The two th with A cos th + B sin th = C, and 1 when they exist (the arc cosine argument within 1 + acos_tol)."""
    R = wp.sqrt(A * A + B * B)
    ok = int(0)
    x = float(0.0)
    if R > sing:
        x = C / R
        if wp.abs(x) <= 1.0 + acos_tol:
            ok = 1
        else:
            x = 0.0
    a = wp.acos(wp.clamp(x, -1.0, 1.0))
    phi = wp.atan2(B, A)
    return phi + a, phi - a, ok


@wp.func
def sp1(w: wp.vec3, u: wp.vec3, v: wp.vec3, sing: float):
    """th with rot(w, th) u = v across w; 1 when u has no component across w (a free angle)."""
    up = proj(w, u)
    vp = proj(w, v)
    th = wp.atan2(-wp.dot(up, wp.cross(w, vp)), wp.dot(up, vp))
    s = int(0)
    if wp.dot(up, up) < sing * sing:
        s = 1
    return th, s


@wp.func
def sp4(w: wp.vec3, u: wp.vec3, n: wp.vec3, d: float, sing: float, acos_tol: float):
    up = proj(w, u)
    return cos_sin(wp.dot(up, n), wp.dot(wp.cross(w, up), n), d - wp.dot(n, w) * wp.dot(u, w), sing, acos_tol)


@wp.func
def sp3(w: wp.vec3, u: wp.vec3, v: wp.vec3, delta: float, sing: float, acos_tol: float):
    up = proj(w, u)
    vp = proj(w, v)
    dz = wp.dot(u, w) - wp.dot(v, w)
    C = (wp.dot(up, up) + wp.dot(vp, vp) - (delta * delta - dz * dz)) * 0.5
    return cos_sin(wp.dot(up, vp), wp.dot(wp.cross(w, up), vp), C, sing, acos_tol)


@wp.func
def wrap(q: float):
    """q moved to [-pi, pi) (numpy remainder(q + pi, 2 pi) - pi)."""
    return q + PI - TWO_PI * wp.floor((q + PI) / TWO_PI) - PI


@wp.func
def fk_rt(w: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3), MR: wp.mat33, Mt: wp.vec3,
          q0: float, q1: float, q2: float, q3: float, q4: float, q5: float):
    """tool0 rotation and position of one joint vector (the chain of studio.analytic_ik.AnalyticIK.fk)."""
    R = wp.identity(n=3, dtype=float)
    t = wp.vec3(0.0)
    for k in range(6):
        qk = q0
        if k == 1:
            qk = q1
        elif k == 2:
            qk = q2
        elif k == 3:
            qk = q3
        elif k == 4:
            qk = q4
        elif k == 5:
            qk = q5
        Rk = rotm(w[k], qk)
        t = t + R @ (p[k] - Rk @ p[k])
        R = R @ Rk
    return R @ MR, R @ Mt + t


@wp.kernel
def fk_kernel(Q: wp.array2d(dtype=float), w: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3),
              MR: wp.mat33, Mt: wp.vec3, outR: wp.array(dtype=wp.mat33), outT: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    R, t = fk_rt(w, p, MR, Mt, Q[i, 0], Q[i, 1], Q[i, 2], Q[i, 3], Q[i, 4], Q[i, 5])
    outR[i] = R
    outT[i] = t


@wp.func
def store(i: int, code: int, ok: int, a: float, b: float, c: float, d: float, e: float, f: float,
          RT: wp.mat33, tT: wp.vec3, w: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3), MR: wp.mat33,
          Mt: wp.vec3, vm: float, vr: float, Q: wp.array3d(dtype=float), V: wp.array2d(dtype=wp.int32),
          E: wp.array3d(dtype=float)):
    """Wrap one branch to [-pi, pi), verify it by forward kinematics and write it out."""
    q0 = wrap(a)
    q1 = wrap(b)
    q2 = wrap(c)
    q3 = wrap(d)
    q4 = wrap(e)
    q5 = wrap(f)
    good = ok
    s = q0 + q1 + q2 + q3 + q4 + q5
    if not wp.isfinite(s):
        good = 0
        q0 = 0.0
        q1 = 0.0
        q2 = 0.0
        q3 = 0.0
        q4 = 0.0
        q5 = 0.0
    FR, Ft = fk_rt(w, p, MR, Mt, q0, q1, q2, q3, q4, q5)
    dp = wp.length(Ft - tT)
    D = FR - RT
    dr = wp.sqrt(wp.ddot(D, D))
    if not (dp < vm and dr < vr):
        good = 0
    Q[i, code, 0] = q0
    Q[i, code, 1] = q1
    Q[i, code, 2] = q2
    Q[i, code, 3] = q3
    Q[i, code, 4] = q4
    Q[i, code, 5] = q5
    V[i, code] = good
    E[i, code, 0] = dp
    E[i, code, 1] = dr


@wp.kernel
def ik_opw_kernel(Rs: wp.array(dtype=wp.mat33), ts: wp.array(dtype=wp.vec3), hint: wp.array2d(dtype=float),
                  w: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3), MR: wp.mat33, Mt: wp.vec3,
                  MinvR: wp.mat33, Wc: wp.vec3, Wtool: wp.vec3, a6: wp.vec3, sing: float, acos_tol: float,
                  vm: float, vr: float,
                  Q: wp.array3d(dtype=float), V: wp.array2d(dtype=wp.int32), E: wp.array3d(dtype=float)):
    i = wp.tid()
    R = Rs[i]
    t = ts[i]
    Wt = R @ Wtool + t
    RT = R @ MinvR
    n0 = w[1]
    a1, b1, v1 = sp4(w[0], Wt - p[0], n0, wp.dot(n0, Wc - p[0]), sing, acos_tol)
    for s1 in range(2):
        q1 = -a1
        if s1 == 1:
            q1 = -b1
        Pp = p[0] + rotv(w[0], -q1, Wt - p[0])
        a3, b3, v3 = sp3(w[2], Wc - p[2], p[1] - p[2], wp.length(Pp - p[1]), sing, acos_tol)
        for s3 in range(2):
            q3 = a3
            if s3 == 1:
                q3 = b3
            q2, g2 = sp1(w[1], (p[2] - p[1]) + rotv(w[2], q3, Wc - p[2]), Pp - p[1], sing)
            Rw = wp.transpose(rotm(w[0], q1) @ rotm(w[1], q2) @ rotm(w[2], q3)) @ RT
            v = Rw @ w[5]
            a5, b5, v5 = sp4(w[4], w[5], w[3], wp.dot(v, w[3]), sing, acos_tol)
            for s5 in range(2):
                q5 = a5
                if s5 == 1:
                    q5 = b5
                q4, g4 = sp1(w[3], rotv(w[4], q5, w[5]), v, sing)
                if g4 == 1:
                    q4 = hint[i, 3]
                R4 = rotm(w[3], q4)
                q5b, g5 = sp1(w[4], w[5], wp.transpose(R4) @ v, sing)
                R6 = wp.transpose(R4 @ rotm(w[4], q5b)) @ Rw
                q6, g6 = sp1(w[5], a6, R6 @ a6, sing)
                store(i, s1 * 4 + s3 * 2 + s5, v1 * v3 * v5, q1, q2, q3, q4, q5b, q6, R, t, w, p, MR, Mt, vm, vr,
                      Q, V, E)


@wp.kernel
def ik_ur_kernel(Rs: wp.array(dtype=wp.mat33), ts: wp.array(dtype=wp.vec3), hint: wp.array2d(dtype=float),
                 w: wp.array(dtype=wp.vec3), p: wp.array(dtype=wp.vec3), MR: wp.mat33, Mt: wp.vec3,
                 MinvR: wp.mat33, Minvt: wp.vec3, P45: wp.vec3, P56: wp.vec3, P56tool: wp.vec3, a4: wp.vec3,
                 sing: float, acos_tol: float, vm: float, vr: float,
                 Q: wp.array3d(dtype=float), V: wp.array2d(dtype=wp.int32), E: wp.array3d(dtype=float)):
    i = wp.tid()
    R = Rs[i]
    t = ts[i]
    n0 = w[1]
    P56t = R @ P56tool + t
    TMR = R @ MinvR
    TMt = R @ Minvt + t
    a1, b1, v1 = sp4(w[0], P56t - p[0], n0, wp.dot(n0, P56 - p[0]), sing, acos_tol)
    for s1 in range(2):
        q1 = -a1
        if s1 == 1:
            q1 = -b1
        Rw = wp.transpose(rotm(w[0], q1)) @ TMR
        v = Rw @ w[5]
        a5, b5, v5 = sp4(w[4], w[5], n0, wp.dot(v, n0), sing, acos_tol)
        for s5 in range(2):
            q5 = a5
            if s5 == 1:
                q5 = b5
            u6 = wp.transpose(Rw) @ n0
            q6, g6 = sp1(w[5], u6, wp.transpose(rotm(w[4], q5)) @ n0, sing)
            if g6 == 1:
                q6 = hint[i, 5]
            R6 = rotm(w[5], q6)
            q5b, g5 = sp1(w[4], R6 @ u6, n0, sing)
            R234 = Rw @ wp.transpose(R6) @ wp.transpose(rotm(w[4], q5b))
            Y = p[5] + rotv(w[5], -q6, P45 - p[5])
            X1 = TMR @ Y + TMt
            X = p[0] + rotv(w[0], -q1, X1 - p[0])
            a3, b3, v3 = sp3(w[2], P45 - p[2], p[1] - p[2], wp.length(X - p[1]), sing, acos_tol)
            for s3 in range(2):
                q3 = a3
                if s3 == 1:
                    q3 = b3
                q2, g2 = sp1(w[1], (p[2] - p[1]) + rotv(w[2], q3, P45 - p[2]), X - p[1], sing)
                R4 = wp.transpose(rotm(w[1], q2) @ rotm(w[2], q3)) @ R234
                q4, g4 = sp1(w[3], a4, R4 @ a4, sing)
                store(i, s1 * 4 + s5 * 2 + s3, v1 * v5 * v3, q1, q2, q3, q4, q5b, q6, R, t, w, p, MR, Mt, vm, vr,
                      Q, V, E)
