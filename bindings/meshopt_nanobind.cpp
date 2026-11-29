// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Optional module `_lithocam_meshopt`, built only when LITHOCAM_MESHOPT_DIR names a meshoptimizer source tree (see
// CMakeLists.txt; the `_lithocam` module does not change). Two entry points on numpy arrays, each with the GIL
// released while it runs:
//
// * simplify: meshoptimizer's edge-collapse simplifier, meshopt_simplifyWithAttributes with no attributes and an
//   optional per-vertex lock (meshoptimizer, MIT, https://github.com/zeux/meshoptimizer, tested at tag v1.3). The
//   result indexes the input vertices; no vertex moves. The library's result error is its own estimate (a quadric
//   distance), not a bound: python/src/lithocam/meshsimplify.py measures every result with `closest` below.
// * closest: exact closest point on a triangle mesh for many points, on an AABB tree (median split, best-first
//   descent pruned by the box distance), in double precision. Per point: distance, face, barycentric weights. The
//   points are split into fixed contiguous blocks across threads, so the result does not depend on the thread count.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "meshoptimizer.h"

namespace nb = nanobind;

namespace {

template <typename T, std::size_t N>
nb::ndarray<nb::numpy, T, nb::ndim<N>> owned(std::unique_ptr<T[]> buf, const std::size_t (&shape)[N]) {
    T* p = buf.release();
    nb::capsule owner(p, [](void* q) noexcept { delete[] static_cast<T*>(q); });
    return nb::ndarray<nb::numpy, T, nb::ndim<N>>(p, N, shape, owner);
}

struct V3 {
    double x, y, z;
};
inline V3 sub(const V3& a, const V3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline double dot(const V3& a, const V3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double dist2(const V3& a, const V3& b) {
    const V3 d = sub(a, b);
    return dot(d, d);
}

// Squared distance from p to triangle (a, b, c) and the barycentric weights of the closest point: the projection on
// the plane when it falls inside the triangle, else the nearest point of the three edges (the rule of
// statue._closest_on_tris). An edge result has exact zero weights off the edge, a vertex result two exact zeros.
inline double closest_on_tri(const V3& p, const V3& a, const V3& b, const V3& c, double w[3]) {
    const V3 ab = sub(b, a), ac = sub(c, a), n = cross(ab, ac);
    const double nn = dot(n, n);
    if (nn > 0.0) {
        const double d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac);
        const double den = d00 * d11 - d01 * d01;
        if (den > 0.0) {
            const double t = dot(sub(p, a), n) / nn;
            const V3 q = {p.x - t * n.x, p.y - t * n.y, p.z - t * n.z};
            const V3 aq = sub(q, a);
            const double d20 = dot(aq, ab), d21 = dot(aq, ac);
            const double v = (d11 * d20 - d01 * d21) / den, u2 = (d00 * d21 - d01 * d20) / den, u = 1.0 - v - u2;
            if (u >= 0.0 && v >= 0.0 && u2 >= 0.0) {
                w[0] = u;
                w[1] = v;
                w[2] = u2;
                return dist2(p, q);
            }
        }
    }
    const V3* P[3] = {&a, &b, &c};
    double best = std::numeric_limits<double>::infinity();
    for (int e = 0; e < 3; ++e) {
        const V3& s0 = *P[e];
        const V3& s1 = *P[(e + 1) % 3];
        const V3 E = sub(s1, s0);
        const double ee = dot(E, E);
        double t = ee > 0.0 ? dot(sub(p, s0), E) / ee : 0.0;
        t = std::min(1.0, std::max(0.0, t));
        const V3 q = {s0.x + t * E.x, s0.y + t * E.y, s0.z + t * E.z};
        const double d = dist2(p, q);
        if (d < best) {
            best = d;
            w[0] = w[1] = w[2] = 0.0;
            w[e] = 1.0 - t;
            w[(e + 1) % 3] = t;
        }
    }
    return best;
}

struct Node {
    double lo[3], hi[3];
    std::int64_t left = -1, right = -1;   // children; -1 at a leaf
    std::int64_t start = 0, count = 0;    // leaf range in Tree::order
};

class Tree {
public:
    Tree(const double* V, std::size_t nv, const std::int64_t* F, std::size_t nf) : V_(V), F_(F) {
        for (std::size_t i = 0; i < 3 * nf; ++i)
            if (F[i] < 0 || static_cast<std::size_t>(F[i]) >= nv) throw std::out_of_range("closest: face index out of range");
        order_.resize(nf);
        cen_.resize(3 * nf);
        for (std::size_t f = 0; f < nf; ++f) {
            order_[f] = static_cast<std::int64_t>(f);
            for (int k = 0; k < 3; ++k)
                cen_[3 * f + k] = (V[3 * F[3 * f] + k] + V[3 * F[3 * f + 1] + k] + V[3 * F[3 * f + 2] + k]) / 3.0;
        }
        nodes_.reserve(nf > 0 ? 2 * (nf / kLeaf + 1) : 1);
        if (nf > 0) build(0, static_cast<std::int64_t>(nf));
    }

    // Closest point on the mesh to p: squared distance, face (-1 for an empty mesh), barycentric weights.
    double query(const V3& p, std::int64_t& face, double w[3]) const {
        double best = std::numeric_limits<double>::infinity();
        face = -1;
        w[0] = w[1] = w[2] = 0.0;
        if (nodes_.empty()) return best;
        std::vector<std::pair<std::int64_t, double>> stack;
        stack.reserve(64);
        stack.emplace_back(0, box_d2(nodes_[0], p));
        double wt[3];
        while (!stack.empty()) {
            const auto [ni, bd] = stack.back();
            stack.pop_back();
            if (bd >= best) continue;
            const Node& nd = nodes_[static_cast<std::size_t>(ni)];
            if (nd.left < 0) {
                for (std::int64_t k = nd.start; k < nd.start + nd.count; ++k) {
                    const std::int64_t f = order_[static_cast<std::size_t>(k)];
                    const double d = closest_on_tri(p, vtx(f, 0), vtx(f, 1), vtx(f, 2), wt);
                    if (d < best || (d == best && f < face)) {   // ties to the lowest face index
                        best = d;
                        face = f;
                        w[0] = wt[0];
                        w[1] = wt[1];
                        w[2] = wt[2];
                    }
                }
                continue;
            }
            const double dl = box_d2(nodes_[static_cast<std::size_t>(nd.left)], p);
            const double dr = box_d2(nodes_[static_cast<std::size_t>(nd.right)], p);
            if (dl <= dr) {   // nearer child on top
                stack.emplace_back(nd.right, dr);
                stack.emplace_back(nd.left, dl);
            } else {
                stack.emplace_back(nd.left, dl);
                stack.emplace_back(nd.right, dr);
            }
        }
        return best;
    }

private:
    static constexpr std::int64_t kLeaf = 4;
    const double* V_;
    const std::int64_t* F_;
    std::vector<std::int64_t> order_;
    std::vector<double> cen_;
    std::vector<Node> nodes_;

    V3 vtx(std::int64_t f, int k) const {
        const double* q = V_ + 3 * F_[3 * f + k];
        return {q[0], q[1], q[2]};
    }

    static double box_d2(const Node& n, const V3& p) {
        const double c[3] = {p.x, p.y, p.z};
        double s = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double d = c[k] < n.lo[k] ? n.lo[k] - c[k] : (c[k] > n.hi[k] ? c[k] - n.hi[k] : 0.0);
            s += d * d;
        }
        return s;
    }

    std::int64_t build(std::int64_t begin, std::int64_t end) {
        const std::int64_t id = static_cast<std::int64_t>(nodes_.size());
        nodes_.emplace_back();
        Node nd;
        double clo[3], chi[3];
        for (int k = 0; k < 3; ++k) {
            nd.lo[k] = clo[k] = std::numeric_limits<double>::infinity();
            nd.hi[k] = chi[k] = -std::numeric_limits<double>::infinity();
        }
        for (std::int64_t i = begin; i < end; ++i) {
            const std::int64_t f = order_[static_cast<std::size_t>(i)];
            for (int j = 0; j < 3; ++j) {
                const double* q = V_ + 3 * F_[3 * f + j];
                for (int k = 0; k < 3; ++k) {
                    nd.lo[k] = std::min(nd.lo[k], q[k]);
                    nd.hi[k] = std::max(nd.hi[k], q[k]);
                }
            }
            for (int k = 0; k < 3; ++k) {
                clo[k] = std::min(clo[k], cen_[3 * f + k]);
                chi[k] = std::max(chi[k], cen_[3 * f + k]);
            }
        }
        if (end - begin <= kLeaf) {
            nd.start = begin;
            nd.count = end - begin;
            nodes_[static_cast<std::size_t>(id)] = nd;
            return id;
        }
        int axis = 0;
        for (int k = 1; k < 3; ++k)
            if (chi[k] - clo[k] > chi[axis] - clo[axis]) axis = k;
        const std::int64_t mid = begin + (end - begin) / 2;
        const double* cen = cen_.data();
        std::nth_element(order_.begin() + begin, order_.begin() + mid, order_.begin() + end,
                         [cen, axis](std::int64_t a, std::int64_t b) {
                             const double ca = cen[3 * a + axis], cb = cen[3 * b + axis];
                             return ca < cb || (ca == cb && a < b);
                         });
        nd.left = build(begin, mid);
        nd.right = build(mid, end);
        nodes_[static_cast<std::size_t>(id)] = nd;
        return id;
    }
};

using VArr = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using FArr = nb::ndarray<const std::int64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using V32 = nb::ndarray<const float, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using F32 = nb::ndarray<const std::uint32_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using Lock = nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

}  // namespace

NB_MODULE(_lithocam_meshopt, m) {
    m.attr("MESHOPTIMIZER_VERSION") = MESHOPTIMIZER_VERSION;
    m.attr("LockBorder") = static_cast<unsigned>(meshopt_SimplifyLockBorder);
    m.attr("ErrorAbsolute") = static_cast<unsigned>(meshopt_SimplifyErrorAbsolute);
    m.attr("Prune") = static_cast<unsigned>(meshopt_SimplifyPrune);
    m.attr("PreserveFolds") = static_cast<unsigned>(meshopt_SimplifyPreserveFolds);
    m.attr("VertexLock") = static_cast<unsigned>(meshopt_SimplifyVertex_Lock);

    m.def(
        "simplify",
        [](V32 V, F32 F, float target_error, unsigned options, Lock lock, std::size_t target_index_count) {
            const std::size_t nv = V.shape(0), nf = F.shape(0), ni = 3 * nf;
            if (lock.shape(0) != 0 && lock.shape(0) != nv)
                throw std::invalid_argument("simplify: lock must be empty or one value per vertex");
            if (!(target_error >= 0.0f)) throw std::invalid_argument("simplify: target_error must be >= 0");
            if (target_index_count > ni) throw std::invalid_argument("simplify: target_index_count above the input");
            const std::uint32_t* idx = F.data();
            for (std::size_t i = 0; i < ni; ++i)
                if (idx[i] >= nv) throw std::out_of_range("simplify: face index out of range");
            std::unique_ptr<std::uint32_t[]> dst(new std::uint32_t[ni > 0 ? ni : 3]);
            float err = 0.0f;
            std::size_t k = 0;
            {
                nb::gil_scoped_release unlocked;
                if (ni > 0)
                    k = meshopt_simplifyWithAttributes(dst.get(), idx, ni, V.data(), nv, 3 * sizeof(float), nullptr, 0,
                                                       nullptr, 0, lock.shape(0) ? lock.data() : nullptr,
                                                       target_index_count, target_error, options, &err);
            }
            const std::size_t shape[2] = {k / 3, 3};
            return nb::make_tuple(owned<std::uint32_t, 2>(std::move(dst), shape), err);
        },
        nb::arg("V"), nb::arg("F"), nb::arg("target_error"), nb::arg("options"), nb::arg("lock"),
        nb::arg("target_index_count") = 0,
        "meshopt_simplifyWithAttributes (no attributes): (faces (k, 3) uint32 into V, the library's result error). "
        "V float32 (n, 3), F uint32 (m, 3), lock uint8 per vertex or empty, options a bitmask of the attributes "
        "LockBorder, ErrorAbsolute, Prune, PreserveFolds. With ErrorAbsolute both errors are in V's units.");

    m.def(
        "closest",
        [](VArr V, FArr F, VArr P, int threads) {
            const std::size_t nq = P.shape(0);
            Tree tree(V.data(), V.shape(0), F.data(), F.shape(0));
            std::unique_ptr<double[]> dist(new double[nq > 0 ? nq : 1]);
            std::unique_ptr<std::int64_t[]> face(new std::int64_t[nq > 0 ? nq : 1]);
            std::unique_ptr<double[]> bary(new double[nq > 0 ? 3 * nq : 3]);
            {
                nb::gil_scoped_release unlocked;
                unsigned nt = threads > 0 ? static_cast<unsigned>(threads) : std::thread::hardware_concurrency();
                nt = std::max(1u, std::min<unsigned>(nt, static_cast<unsigned>((nq + 1023) / 1024)));
                const double* p = P.data();
                auto work = [&](std::size_t a, std::size_t b) {
                    for (std::size_t i = a; i < b; ++i) {
                        std::int64_t f;
                        const double d2 = tree.query({p[3 * i], p[3 * i + 1], p[3 * i + 2]}, f, bary.get() + 3 * i);
                        dist[i] = std::sqrt(d2);
                        face[i] = f;
                    }
                };
                if (nt <= 1) {
                    work(0, nq);
                } else {
                    std::vector<std::thread> pool;
                    const std::size_t step = (nq + nt - 1) / nt;
                    for (unsigned t = 0; t < nt; ++t) {
                        const std::size_t a = t * step, b = std::min(nq, a + step);
                        if (a < b) pool.emplace_back(work, a, b);
                    }
                    for (auto& th : pool) th.join();
                }
            }
            const std::size_t s1[1] = {nq}, s2[2] = {nq, 3};
            return nb::make_tuple(owned<double, 1>(std::move(dist), s1), owned<std::int64_t, 1>(std::move(face), s1),
                                  owned<double, 2>(std::move(bary), s2));
        },
        nb::arg("V"), nb::arg("F"), nb::arg("P"), nb::arg("threads") = 0,
        "Exact closest point on the mesh (V float64 (n, 3), F int64 (m, 3)) to each row of P float64 (q, 3): "
        "(distance (q,), face (q,) int64, barycentric weights (q, 3)). threads <= 0: one per logical CPU; the result "
        "does not depend on it. Distance inf and face -1 on an empty mesh.");
}
