// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Optional module `_lithocam_meshquery`, built only with -DLITHOCAM_MESHQUERY=ON (see CMakeLists.txt; the `_lithocam`
// module does not change). One class, GridQuery: the closest point on a triangle mesh within the cells
// lithocam.statue.MeshQuery.closest searches, for the statue cutter guard (studio/statue_ops.py CutterGuard), which
// spends most of a link plan in that numpy query.
//
// The answer is MeshQuery.closest's by construction, not a different query with a tolerance:
// * Candidates. MeshQuery puts each triangle in every cell (edge h) its bounding box meets and, for a point in cell
//   c, reads the cells c - m .. c + m per axis. Here a triangle is a candidate exactly when its cell range
//   (floor(min / h) .. floor(max / h), the same expressions) meets that block; no other triangle is read. The search
//   is an AABB tree (the build of meshopt_nanobind.cpp) pruned by the block and by the box distance.
// * Arithmetic. closest_on_tri follows statue._closest_on_tris operation by operation (the plane projection, the
//   barycentric test with the same thresholds, then the three edges in the same order with a strict "nearer"), in
//   double precision, with floating-point contraction off. A value can differ from numpy's by the rounding of single
//   operations only (numpy's einsum may sum three products in another order).
// * Ties. The nearest candidate wins; candidates at the same distance (after the square root, as numpy compares)
//   go to the lowest face index, as numpy's stable lexsort over (distance, face) does.
// * No candidate: distance inf, face -1, point and weights 0, as numpy.
// Points are split into fixed contiguous blocks across threads; a point's answer does not depend on the others, so
// the result does not depend on the thread count. The GIL is released while the query runs.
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

#if defined(__GNUC__) || defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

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
// The order numpy 2.x einsum("ij,ij->i") sums three products on x86-64 (measured: x, z, then y); another order
// changes results by one rounding only.
inline double dot(const V3& a, const V3& b) { return (a.x * b.x + a.z * b.z) + a.y * b.y; }
inline V3 cross(const V3& a, const V3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

// statue._closest_on_tris for one point and one triangle: the squared distance, the closest point q and the
// barycentric weights w. Thresholds and order as there (nn > 1e-24; ee floored at 1e-30; edges ab, bc, ca; an edge
// replaces the result only when the projection is outside the triangle and the edge is strictly nearer).
inline double closest_on_tri(const V3& p, const V3& a, const V3& b, const V3& c, V3& q, double w[3]) {
    const V3 ab = sub(b, a), ac = sub(c, a), n = cross(ab, ac);
    const double nn = dot(n, n);
    const bool good = nn > 1e-24;
    const V3 ap = sub(p, a);
    const double t = good ? dot(ap, n) / nn : 0.0;
    const V3 pq = {p.x - t * n.x, p.y - t * n.y, p.z - t * n.z};
    const double d00 = dot(ab, ab), d01 = dot(ab, ac), d11 = dot(ac, ac);
    const V3 aq = sub(pq, a);
    const double d20 = dot(aq, ab), d21 = dot(aq, ac);
    const double den = good ? d00 * d11 - d01 * d01 : 1.0;
    const double v = (d11 * d20 - d01 * d21) / den;
    const double ww = (d00 * d21 - d01 * d20) / den;
    const double u = 1.0 - v - ww;
    const bool inside = good && (u >= 0.0) && (v >= 0.0) && (ww >= 0.0);
    q = pq;
    w[0] = u;
    w[1] = v;
    w[2] = ww;
    const V3 dq = sub(p, pq);
    double best = inside ? dot(dq, dq) : std::numeric_limits<double>::infinity();
    if (inside) return best;
    const V3* S[3] = {&a, &b, &c};
    for (int e = 0; e < 3; ++e) {
        const V3& s0 = *S[e];
        const V3& s1 = *S[(e + 1) % 3];
        const V3 E = sub(s1, s0);
        const double ee = dot(E, E);
        double tt = dot(sub(p, s0), E) / std::max(ee, 1e-30);
        tt = tt < 0.0 ? 0.0 : (tt > 1.0 ? 1.0 : tt);
        const V3 qe = {s0.x + tt * E.x, s0.y + tt * E.y, s0.z + tt * E.z};
        const V3 de = sub(p, qe);
        const double d = dot(de, de);
        if (d < best) {
            best = d;
            q = qe;
            w[0] = w[1] = w[2] = 0.0;
            w[e] = 1.0 - tt;
            w[(e + 1) % 3] = tt;
        }
    }
    return best;
}

struct Node {
    double lo[3], hi[3];
    std::int64_t clo[3], chi[3];          // the cell range of the node's triangles (union)
    std::int64_t left = -1, right = -1;   // children; -1 at a leaf
    std::int64_t start = 0, count = 0;    // leaf range in order_
};

using VArr = nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;
using FArr = nb::ndarray<const std::int64_t, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

class GridQuery {
public:
    GridQuery(VArr V, FArr F, double h) : h_(h) {
        if (!(h > 0.0)) throw std::invalid_argument("GridQuery: h must be > 0");
        const std::size_t nv = V.shape(0), nf = F.shape(0);
        V_.assign(V.data(), V.data() + 3 * nv);
        F_.assign(F.data(), F.data() + 3 * nf);
        for (std::size_t i = 0; i < 3 * nf; ++i)
            if (F_[i] < 0 || static_cast<std::size_t>(F_[i]) >= nv)
                throw std::out_of_range("GridQuery: face index out of range");
        order_.resize(nf);
        cen_.resize(3 * nf);
        tlo_.resize(3 * nf);
        thi_.resize(3 * nf);
        for (std::size_t f = 0; f < nf; ++f) {
            order_[f] = static_cast<std::int64_t>(f);
            for (int k = 0; k < 3; ++k) {
                const double a = V_[3 * F_[3 * f] + k], b = V_[3 * F_[3 * f + 1] + k], c = V_[3 * F_[3 * f + 2] + k];
                cen_[3 * f + k] = (a + b + c) / 3.0;
                // MeshQuery: lo = floor(A.min(1) / h), hi = floor(A.max(1) / h)
                tlo_[3 * f + k] = static_cast<std::int64_t>(std::floor(std::min(a, std::min(b, c)) / h_));
                thi_[3 * f + k] = static_cast<std::int64_t>(std::floor(std::max(a, std::max(b, c)) / h_));
            }
        }
        nodes_.reserve(nf > 0 ? 2 * (nf / kLeaf + 1) : 1);
        if (nf > 0) build(0, static_cast<std::int64_t>(nf));
    }

    double h() const { return h_; }
    std::size_t faces() const { return order_.size(); }

    nb::tuple closest(VArr P, std::int64_t m, int threads) const {
        if (m < 1) throw std::invalid_argument("closest: m (cells searched each way) must be >= 1");
        const std::size_t nq = P.shape(0);
        std::unique_ptr<double[]> dist(new double[nq > 0 ? nq : 1]);
        std::unique_ptr<double[]> pts(new double[nq > 0 ? 3 * nq : 3]);
        std::unique_ptr<std::int64_t[]> face(new std::int64_t[nq > 0 ? nq : 1]);
        std::unique_ptr<double[]> bary(new double[nq > 0 ? 3 * nq : 3]);
        {
            nb::gil_scoped_release unlocked;
            unsigned nt = threads > 0 ? static_cast<unsigned>(threads) : std::thread::hardware_concurrency();
            nt = std::max(1u, std::min<unsigned>(nt, static_cast<unsigned>((nq + 2047) / 2048)));
            const double* p = P.data();
            auto work = [&](std::size_t a, std::size_t b) {
                std::vector<std::pair<std::int64_t, double>> stack;
                stack.reserve(128);
                for (std::size_t i = a; i < b; ++i)
                    dist[i] = query({p[3 * i], p[3 * i + 1], p[3 * i + 2]}, m, face[i], pts.get() + 3 * i,
                                    bary.get() + 3 * i, stack);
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
        return nb::make_tuple(owned<double, 1>(std::move(dist), s1), owned<double, 2>(std::move(pts), s2),
                              owned<std::int64_t, 1>(std::move(face), s1), owned<double, 2>(std::move(bary), s2));
    }

private:
    static constexpr std::int64_t kLeaf = 4;
    double h_;
    std::vector<double> V_;
    std::vector<std::int64_t> F_;
    std::vector<std::int64_t> order_, tlo_, thi_;
    std::vector<double> cen_;
    std::vector<Node> nodes_;

    V3 vtx(std::int64_t f, int k) const {
        const double* q = V_.data() + 3 * F_[3 * f + k];
        return {q[0], q[1], q[2]};
    }

    static double box_d2(const Node& n, const double c[3]) {
        double s = 0.0;
        for (int k = 0; k < 3; ++k) {
            const double d = c[k] < n.lo[k] ? n.lo[k] - c[k] : (c[k] > n.hi[k] ? c[k] - n.hi[k] : 0.0);
            s += d * d;
        }
        return s;
    }

    // The nearest candidate triangle of p: its distance (inf without a candidate), face, closest point, weights.
    double query(const V3& p, std::int64_t m, std::int64_t& face, double q[3], double w[3],
                 std::vector<std::pair<std::int64_t, double>>& stack) const {
        const double inf = std::numeric_limits<double>::infinity();
        double best = inf, best2 = inf;        // the best distance and its square
        face = -1;
        q[0] = q[1] = q[2] = 0.0;
        w[0] = w[1] = w[2] = 0.0;
        if (nodes_.empty()) return best;
        const double c[3] = {p.x, p.y, p.z};
        std::int64_t blo[3], bhi[3];
        for (int k = 0; k < 3; ++k) {
            const std::int64_t cell = static_cast<std::int64_t>(std::floor(c[k] / h_));   // MeshQuery: floor(P / h)
            blo[k] = cell - m;
            bhi[k] = cell + m;
        }
        auto meets = [&](const std::int64_t* lo, const std::int64_t* hi) {
            return lo[0] <= bhi[0] && hi[0] >= blo[0] && lo[1] <= bhi[1] && hi[1] >= blo[1] && lo[2] <= bhi[2] &&
                   hi[2] >= blo[2];
        };
        stack.clear();
        if (meets(nodes_[0].clo, nodes_[0].chi)) stack.emplace_back(0, box_d2(nodes_[0], c));
        double wt[3];
        V3 qt;
        while (!stack.empty()) {
            const auto [ni, bd] = stack.back();
            stack.pop_back();
            // a box strictly farther than the best cannot hold a nearer or an equal candidate; the slack covers the
            // rounding of the two different distance expressions, so an equal-distance candidate is never pruned
            if (bd > best2 * (1.0 + 1e-9) + 1e-300) continue;
            const Node& nd = nodes_[static_cast<std::size_t>(ni)];
            if (nd.left < 0) {
                for (std::int64_t k = nd.start; k < nd.start + nd.count; ++k) {
                    const std::int64_t f = order_[static_cast<std::size_t>(k)];
                    if (!meets(tlo_.data() + 3 * f, thi_.data() + 3 * f)) continue;
                    const double d2 = closest_on_tri(p, vtx(f, 0), vtx(f, 1), vtx(f, 2), qt, wt);
                    const double d = std::sqrt(d2);
                    if (d < best || (d == best && (face < 0 || f < face))) {
                        best = d;
                        best2 = d2;
                        face = f;
                        q[0] = qt.x;
                        q[1] = qt.y;
                        q[2] = qt.z;
                        w[0] = wt[0];
                        w[1] = wt[1];
                        w[2] = wt[2];
                    } else if (d == best && d2 > best2) {
                        best2 = d2;                       // keep the pruning bound on the largest square of the tie
                    }
                }
                continue;
            }
            const Node& L = nodes_[static_cast<std::size_t>(nd.left)];
            const Node& R = nodes_[static_cast<std::size_t>(nd.right)];
            const bool ml = meets(L.clo, L.chi), mr = meets(R.clo, R.chi);
            const double dl = ml ? box_d2(L, c) : inf, dr = mr ? box_d2(R, c) : inf;
            if (dl <= dr) {   // nearer child on top
                if (mr) stack.emplace_back(nd.right, dr);
                if (ml) stack.emplace_back(nd.left, dl);
            } else {
                if (ml) stack.emplace_back(nd.left, dl);
                if (mr) stack.emplace_back(nd.right, dr);
            }
        }
        return best;
    }

    std::int64_t build(std::int64_t begin, std::int64_t end) {
        const std::int64_t id = static_cast<std::int64_t>(nodes_.size());
        nodes_.emplace_back();
        Node nd;
        double clo[3], chi[3];
        for (int k = 0; k < 3; ++k) {
            nd.lo[k] = clo[k] = std::numeric_limits<double>::infinity();
            nd.hi[k] = chi[k] = -std::numeric_limits<double>::infinity();
            nd.clo[k] = std::numeric_limits<std::int64_t>::max();
            nd.chi[k] = std::numeric_limits<std::int64_t>::min();
        }
        for (std::int64_t i = begin; i < end; ++i) {
            const std::int64_t f = order_[static_cast<std::size_t>(i)];
            for (int j = 0; j < 3; ++j) {
                const double* q = V_.data() + 3 * F_[3 * f + j];
                for (int k = 0; k < 3; ++k) {
                    nd.lo[k] = std::min(nd.lo[k], q[k]);
                    nd.hi[k] = std::max(nd.hi[k], q[k]);
                }
            }
            for (int k = 0; k < 3; ++k) {
                clo[k] = std::min(clo[k], cen_[3 * f + k]);
                chi[k] = std::max(chi[k], cen_[3 * f + k]);
                nd.clo[k] = std::min(nd.clo[k], tlo_[3 * f + k]);
                nd.chi[k] = std::max(nd.chi[k], thi_[3 * f + k]);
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

}  // namespace

NB_MODULE(_lithocam_meshquery, m) {
    m.attr("API") = 1;
    nb::class_<GridQuery>(m, "GridQuery",
                          "Closest point on a triangle mesh among the triangles lithocam.statue.MeshQuery.closest reads "
                          "(grid cell edge h). V float64 (n, 3), F int64 (m, 3); both are copied.")
        .def(nb::init<VArr, FArr, double>(), nb::arg("V"), nb::arg("F"), nb::arg("h"))
        .def_prop_ro("h", &GridQuery::h)
        .def_prop_ro("faces", &GridQuery::faces)
        .def("closest", &GridQuery::closest, nb::arg("P"), nb::arg("m"), nb::arg("threads") = 1,
             "For each row of P float64 (q, 3): (distance (q,), closest point (q, 3), face (q,) int64, barycentric "
             "weights (q, 3)) of the nearest triangle whose cells meet the block of 2 m + 1 cells per axis around the "
             "point's cell (MeshQuery.closest with m = max(ceil(rmax / h), 1)); inf, 0, -1, 0 without one. threads "
             "<= 0: one per logical CPU; the result does not depend on it.");
}
