// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Module `_lithocam`: the rosetta-generated bindings (generated/auto_nanobind.cpp, included below unchanged; its
// NB_MODULE body becomes the function lithocam_bind_generated) plus hand-written entry points that take and return
// numpy arrays and release the GIL while they work (batch kernels, work counters). Regenerating generated/ does not
// touch this file; new hand-written entry points go here.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>

#include "lithocam/dropcutter.hpp"
#include "lithocam/kinematics.hpp"
#include "lithocam/ladder.hpp"
#include "lithocam/partfield.hpp"
#include "lithocam/pathdrop.hpp"
#include "lithocam/ratecheck.hpp"
#include "lithocam/zmap.hpp"

void lithocam_bind_generated(nanobind::module_ m);
static void lithocam_bind_extra(nanobind::module_& m);

NB_MODULE(_lithocam, m) {
    lithocam_bind_generated(m);
    lithocam_bind_extra(m);
}

// The generated module body, compiled as the function declared above.
#undef NB_MODULE
#define NB_MODULE(name, variable) void lithocam_bind_generated(nanobind::module_ variable)
#include "generated/auto_nanobind.cpp"

namespace {

namespace nb = nanobind;
using In1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// A numpy array that owns a new[] buffer.
template <std::size_t N>
nb::ndarray<nb::numpy, double, nb::ndim<N>> owned(std::unique_ptr<double[]> buf, const std::size_t (&shape)[N]) {
    double* p = buf.release();
    nb::capsule owner(p, [](void* q) noexcept { delete[] static_cast<double*>(q); });
    return nb::ndarray<nb::numpy, double, nb::ndim<N>>(p, N, shape, owner);
}

}  // namespace

static void lithocam_bind_extra(nb::module_& m) {
    using namespace lithocam;

    m.def(
        "drop_cutter_batch",
        [](const Cutter& c, const TriMesh& mesh, In1 xs, In1 ys, int threads) {
            const std::size_t n = xs.shape(0);
            if (ys.shape(0) != n) throw std::invalid_argument("drop_cutter_batch: xs and ys differ in length");
            std::unique_ptr<double[]> out(new double[n > 0 ? n : 1]);
            {
                nb::gil_scoped_release unlocked;
                drop_cutter_batch(c, mesh, xs.data(), ys.data(), n, out.get(), threads);
            }
            const std::size_t shape[1] = {n};
            return owned<1>(std::move(out), shape);
        },
        nb::arg("cutter"), nb::arg("mesh"), nb::arg("xs"), nb::arg("ys"), nb::arg("threads") = 1,
        "drop_cutter at every (xs[k], ys[k]) in one call (float64 arrays), equal bit for bit to the scalar function; "
        "threads <= 0: one per logical CPU. The GIL is released while it runs.");

    m.def(
        "drop_cutter_grid",
        [](const Cutter& c, const TriMesh& mesh, In1 xs, In1 ys, int threads) {
            const std::size_t nx = xs.shape(0), ny = ys.shape(0), n = nx * ny;
            std::unique_ptr<double[]> out(new double[n > 0 ? n : 1]);
            {
                nb::gil_scoped_release unlocked;
                std::vector<double> X(n), Y(n);
                for (std::size_t j = 0; j < ny; ++j)
                    for (std::size_t i = 0; i < nx; ++i) {
                        X[j * nx + i] = xs.data()[i];
                        Y[j * nx + i] = ys.data()[j];
                    }
                drop_cutter_batch(c, mesh, X.data(), Y.data(), n, out.get(), threads);
            }
            const std::size_t shape[2] = {ny, nx};
            return owned<2>(std::move(out), shape);
        },
        nb::arg("cutter"), nb::arg("mesh"), nb::arg("xs"), nb::arg("ys"), nb::arg("threads") = 1,
        "drop_cutter over the grid xs x ys as an (len(ys), len(xs)) array: [j, i] at (xs[i], ys[j]).");

    m.def(
        "drop_counters",
        []() {
            DropCounters d = drop_counters();
            nb::dict r;
            r["queries"] = d.queries;
            r["candidates"] = d.candidates;
            return r;
        },
        "Drop-cutter work counters since the last reset: queries, candidate triangles.");
    m.def("reset_drop_counters", &reset_drop_counters);

    m.def(
        "zmap_counters",
        []() {
            ZMapCounters z = zmap_counters();
            nb::dict r;
            r["moves"] = z.moves;
            r["cells_scanned"] = z.cells_scanned;
            r["cells_touched"] = z.cells_touched;
            r["closed_form_cells"] = z.closed_form_cells;
            r["g_evals"] = z.g_evals;
            r["golden_iterations"] = z.golden_iterations;
            return r;
        },
        "Z-map work counters since the last reset.");
    m.def("reset_zmap_counters", &reset_zmap_counters);

    m.def("zmap_tolerance", &zmap_tolerance, nb::arg("stock"),
          "Height tolerance of the envelope search on this map: stock.tol when positive, else 1e-6 * cell.");
    m.def("cut_move_reference", &cut_move_reference, nb::arg("stock"), nb::arg("cutter"), nb::arg("a"), nb::arg("b"),
          "The Z-map kernel before 2026-11-15 (golden section to 1e-14 on every cell), kept as a test oracle.");
    m.def("cut_passes_threaded", &cut_passes_threaded, nb::arg("stock"), nb::arg("cutter"), nb::arg("passes"),
          nb::arg("threads") = 0, nb::call_guard<nb::gil_scoped_release>(),
          "cut_passes on row bands in parallel; the stock is bit for bit the serial one. threads <= 0: all CPUs.");

    m.def(
        "zigzag_arrays",
        [](const Cutter& c, const TriMesh& mesh, double xmin, double xmax, double ymin, double ymax, double stepover,
           const PathParams& p, int threads) {
            std::vector<std::vector<CLPoint>> passes;
            {
                nb::gil_scoped_release unlocked;
                passes = zigzag_threaded(c, mesh, xmin, xmax, ymin, ymax, stepover, p, threads);
            }
            nb::list out;
            for (const auto& ps : passes) {
                const std::size_t n = ps.size();
                std::unique_ptr<double[]> buf(new double[n > 0 ? 4 * n : 1]);
                for (std::size_t k = 0; k < n; ++k) {
                    buf[4 * k] = ps[k].x;
                    buf[4 * k + 1] = ps[k].y;
                    buf[4 * k + 2] = ps[k].z;
                    buf[4 * k + 3] = ps[k].contact ? 1.0 : 0.0;
                }
                const std::size_t shape[2] = {n, 4};
                out.append(owned<2>(std::move(buf), shape));
            }
            return out;
        },
        nb::arg("cutter"), nb::arg("mesh"), nb::arg("xmin"), nb::arg("xmax"), nb::arg("ymin"), nb::arg("ymax"),
        nb::arg("stepover"), nb::arg("p"), nb::arg("threads") = 1,
        "zigzag as one (n, 4) float array per pass: x, y, z, contact (1.0 or 0.0); the passes on `threads` workers. "
        "The values are those of zigzag's CL points bit for bit.");

    // ---- part distance field and capsule clearance proofs (include/lithocam/partfield.hpp, docs/COLLISION.md)
    using InD = nb::ndarray<const double, nb::c_contig, nb::device::cpu>;
    using InI64 = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using InI32 = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    nb::class_<PartField>(m, "PartField",
                          "Conservative distance field of convex pieces (build_part_field); lower_bound never exceeds "
                          "the true distance to the pieces' union.")
        .def_ro("cell", &PartField::cell)
        .def_ro("eps", &PartField::eps)
        .def_ro("marked", &PartField::marked)
        .def_ro("pieces", &PartField::pieces)
        .def_prop_ro("shape", [](const PartField& f) { return nb::make_tuple(f.n[0], f.n[1], f.n[2]); })
        .def_prop_ro("origin", [](const PartField& f) { return nb::make_tuple(f.origin[0], f.origin[1], f.origin[2]); })
        .def_prop_ro("box", [](const PartField& f) {
            return nb::make_tuple(nb::make_tuple(f.box_lo[0], f.box_lo[1], f.box_lo[2]),
                                  nb::make_tuple(f.box_hi[0], f.box_hi[1], f.box_hi[2]));
        })
        .def_prop_ro("nbytes", [](const PartField& f) { return f.dist.size() * sizeof(float); })
        .def("error_bound", &PartField::error_bound,
             "cell * sqrt(3) + eps: how far lower_bound may lie below the true distance.")
        .def(
            "lower_bound",
            [](const PartField& f, InD pts) {
                if (pts.ndim() != 2 || pts.shape(1) != 3) throw std::invalid_argument("lower_bound: points (n, 3)");
                const std::size_t n = pts.shape(0);
                std::unique_ptr<double[]> out(new double[n > 0 ? n : 1]);
                {
                    nb::gil_scoped_release unlocked;
                    for (std::size_t i = 0; i < n; ++i) out[i] = f.lower_bound(pts.data() + 3 * i);
                }
                const std::size_t shape[1] = {n};
                return owned<1>(std::move(out), shape);
            },
            nb::arg("points"), "Lower bounds of the distance from each point (n, 3) to the solid.");

    m.def(
        "edt_sq_3d",
        [](nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> D, int threads) {
            const std::size_t n0 = D.shape(0), n1 = D.shape(1), n2 = D.shape(2), n = n0 * n1 * n2;
            float* buf = new float[n ? n : 1];
            nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<float*>(p); });
            {
                nb::gil_scoped_release unlocked;
                std::copy(D.data(), D.data() + n, buf);
                edt_sq_3d(buf, n2, n1, n0, threads);   // numpy C order: the last axis is the fastest
            }
            return nb::ndarray<nb::numpy, float, nb::ndim<3>>(buf, {n0, n1, n2}, owner);
        },
        nb::arg("grid"), nb::arg("threads") = 0,
        "Exact squared Euclidean distance transform of a C-contiguous float32 (nx, ny, nz) grid of squared source costs "
        "over all three axes (partfield.cpp edt_line; values >= 5e29 count as infinite). Returns a new array.");
    m.def(
        "stone_grid_bound",
        [](nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> P,
           nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu> g,
           nb::ndarray<const bool, nb::ndim<3>, nb::c_contig, nb::device::cpu> hot, double ox, double oy, double oz,
           double cell, double h, int threads) {
            if (P.shape(1) != 3) throw std::invalid_argument("stone_grid_bound: points (n, 3)");
            for (int d = 0; d < 3; ++d)
                if (g.shape(d) < 2 || hot.shape(d) + 1 != g.shape(d))
                    throw std::invalid_argument("stone_grid_bound: hot must be the grid less one per axis");
            const std::size_t n = P.shape(0);
            std::unique_ptr<double[]> out(new double[n > 0 ? n : 1]);
            std::uint8_t* ins = new std::uint8_t[n > 0 ? n : 1];
            nb::capsule owner(ins, [](void* p) noexcept { delete[] static_cast<std::uint8_t*>(p); });
            {
                nb::gil_scoped_release unlocked;
                const std::int64_t shape[3] = {std::int64_t(g.shape(0)), std::int64_t(g.shape(1)),
                                               std::int64_t(g.shape(2))};
                const double og[3] = {ox, oy, oz};
                stone_grid_bound(P.data(), n, g.data(), reinterpret_cast<const std::uint8_t*>(hot.data()), shape, og,
                                 cell, h, out.get(), ins, threads);
            }
            const std::size_t shape1[1] = {n};
            return nb::make_tuple(owned<1>(std::move(out), shape1),
                                  nb::ndarray<nb::numpy, bool, nb::ndim<1>>(reinterpret_cast<bool*>(ins), 1, shape1,
                                                                             owner));
        },
        nb::arg("points"), nb::arg("grid"), nb::arg("hot"), nb::arg("ox"), nb::arg("oy"), nb::arg("oz"),
        nb::arg("cell"), nb::arg("h"), nb::arg("threads") = 0,
        "The stone guard's trilinear lower bound (stock_guard.StockModel._grid_bound) at points (n, 3) float64 on a "
        "C-contiguous float32 node grid with its bool hot cells (grid less one per axis): (values, inside). A point "
        "outside the grid's cells has inside False and value 0 (the caller reads it). The same doubles as the numpy "
        "code. The GIL is released while it runs.");
    m.def(
        "cylinder_candidates",
        [](nb::ndarray<const bool, nb::ndim<3>, nb::c_contig, nb::device::cpu> has0,
           nb::ndarray<const bool, nb::ndim<3>, nb::c_contig, nb::device::cpu> has1,
           nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> nodes, InI64 start,
           std::int64_t b0, std::int64_t b1, double ox, double oy, double oz, double cell, std::int64_t s0,
           std::int64_t s1, std::int64_t s2, nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> tips,
           nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu> axes, In1 r, In1 t0, In1 t1,
           nb::ndarray<const std::int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu> box, double h, double eps,
           int threads) {
            const std::size_t n = tips.shape(0);
            if (tips.shape(1) != 3 || axes.shape(0) != n || axes.shape(1) != 3 || r.shape(0) != n ||
                t0.shape(0) != n || t1.shape(0) != n || box.shape(0) != n || box.shape(1) != 6)
                throw std::invalid_argument("cylinder_candidates: tips, axes (n, 3), r, t0, t1 (n,), box (n, 6)");
            if (nodes.shape(1) != 3 || b0 <= 0 || b1 <= 0 || b0 % b1 != 0 ||
                start.shape(0) != has1.shape(0) * has1.shape(1) * has1.shape(2) + 1)
                throw std::invalid_argument("cylinder_candidates: block arrays do not match");
            CylinderGrid G;
            G.origin[0] = ox;
            G.origin[1] = oy;
            G.origin[2] = oz;
            G.cell = cell;
            G.shape[0] = s0;
            G.shape[1] = s1;
            G.shape[2] = s2;
            G.b0 = b0;
            G.b1 = b1;
            for (int d = 0; d < 3; ++d) {
                G.m0[d] = std::int64_t(has0.shape(d));
                G.m1[d] = std::int64_t(has1.shape(d));
            }
            G.has0 = reinterpret_cast<const std::uint8_t*>(has0.data());
            G.has1 = reinterpret_cast<const std::uint8_t*>(has1.data());
            G.nodes = nodes.data();
            G.start = start.data();
            auto* cnt = new std::vector<std::int64_t>();
            auto* nd = new std::vector<std::int32_t>();
            {
                nb::gil_scoped_release unlocked;
                cylinder_candidates(G, n, tips.data(), axes.data(), r.data(), t0.data(), t1.data(), box.data(), h,
                                    eps, *cnt, *nd, threads);
            }
            if (cnt->capacity() == 0) cnt->reserve(1);      // a valid pointer for an empty result
            if (nd->capacity() == 0) nd->reserve(3);
            nb::capsule oc(cnt, [](void* p) noexcept { delete static_cast<std::vector<std::int64_t>*>(p); });
            nb::capsule on(nd, [](void* p) noexcept { delete static_cast<std::vector<std::int32_t>*>(p); });
            const std::size_t sc[1] = {n};
            const std::size_t sn[2] = {nd->size() / 3, 3};
            return nb::make_tuple(nb::ndarray<nb::numpy, std::int64_t, nb::ndim<1>>(cnt->data(), 1, sc, oc),
                                  nb::ndarray<nb::numpy, std::int32_t, nb::ndim<2>>(nd->data(), 2, sn, on));
        },
        nb::arg("has0"), nb::arg("has1"), nb::arg("nodes"), nb::arg("start"), nb::arg("b0"), nb::arg("b1"),
        nb::arg("ox"), nb::arg("oy"), nb::arg("oz"), nb::arg("cell"), nb::arg("s0"), nb::arg("s1"), nb::arg("s2"),
        nb::arg("tips"), nb::arg("axes"), nb::arg("r"), nb::arg("t0"), nb::arg("t1"), nb::arg("box"), nb::arg("h"),
        nb::arg("eps"), nb::arg("threads") = 0,
        "Candidate stone nodes of the stone guard's exact cylinder read (stock_guard.cylinder_gaps): (count per "
        "cylinder int64, nodes (N, 3) int32 grid indices in cylinder order). Every node that read may ask, and its "
        "least one, is among them. The GIL is released while it runs.");
    m.def(
        "build_part_field",
        [](InD verts, InI64 vert_off, InI32 faces, InI64 face_off, double cell, double pad, double eps,
           std::size_t max_nodes, int threads) {
            if (verts.ndim() != 2 || verts.shape(1) != 3) throw std::invalid_argument("build_part_field: verts (n, 3)");
            const std::size_t np = vert_off.shape(0) ? vert_off.shape(0) - 1 : 0;
            if (face_off.shape(0) != vert_off.shape(0))
                throw std::invalid_argument("build_part_field: face_off and vert_off differ in length");
            if (np && static_cast<std::size_t>(vert_off.data()[np]) != verts.shape(0))
                throw std::invalid_argument("build_part_field: vert_off[-1] != len(verts)");
            if (np && static_cast<std::size_t>(face_off.data()[np]) != faces.shape(0))
                throw std::invalid_argument("build_part_field: face_off[-1] != len(faces)");
            FieldParams p;
            p.cell = cell;
            p.pad = pad;
            p.eps = eps;
            p.max_nodes = max_nodes;
            nb::gil_scoped_release unlocked;
            return build_part_field(verts.data(), vert_off.data(), faces.data(), face_off.data(), np, p, threads);
        },
        nb::arg("verts"), nb::arg("vert_off"), nb::arg("faces"), nb::arg("face_off"), nb::arg("cell") = 2.0,
        nb::arg("pad") = 40.0, nb::arg("eps") = 1e-3, nb::arg("max_nodes") = 48000000, nb::arg("threads") = 0,
        "Distance field of convex pieces: verts (n, 3) float64 back to back, vert_off (pieces + 1) int64, faces "
        "(Tesseract face lists, int32, vertex indices local to the piece), face_off (pieces + 1) int64.");

    auto to_caps = [](InD caps) {
        if (caps.ndim() != 2 || caps.shape(1) != 8)
            throw std::invalid_argument("capsules: (k, 8) [link, ax, ay, az, bx, by, bz, r]");
        std::vector<Capsule> out(caps.shape(0));
        for (std::size_t c = 0; c < out.size(); ++c) {
            const double* r = caps.data() + 8 * c;
            out[c].link = static_cast<int>(r[0]);
            for (int a = 0; a < 3; ++a) out[c].a[a] = r[1 + a], out[c].b[a] = r[4 + a];
            out[c].r = r[7];
        }
        return out;
    };
    auto check_shape = [](InD X, const char* what) {
        if (X.ndim() != 4 || X.shape(2) != 3 || X.shape(3) != 4)
            throw std::invalid_argument(std::string(what) + ": transforms (n, links, 3, 4)");
    };
    m.def(
        "field_check_poses",
        [to_caps, check_shape](const PartField& f, InD caps, InD X, double margin, int threads,
                               bool with_clearance) -> nb::object {
            check_shape(X, "field_check_poses");
            std::vector<Capsule> C = to_caps(caps);
            const std::size_t n = X.shape(0), L = X.shape(1);
            std::unique_ptr<std::uint8_t[]> out(new std::uint8_t[n > 0 ? n : 1]);
            std::unique_ptr<double[]> clr(with_clearance ? new double[n > 0 ? n : 1] : nullptr);
            {
                nb::gil_scoped_release unlocked;
                field_check_poses(f, C.data(), C.size(), X.data(), n, L, margin, out.get(), threads, clr.get());
            }
            std::uint8_t* p = out.release();
            nb::capsule owner(p, [](void* q) noexcept { delete[] static_cast<std::uint8_t*>(q); });
            const std::size_t shape[1] = {n};
            nb::object mask = nb::cast(nb::ndarray<nb::numpy, std::uint8_t, nb::ndim<1>>(p, 1, shape, owner));
            if (!with_clearance) return mask;
            return nb::make_tuple(mask, nb::cast(owned<1>(std::move(clr), shape)));
        },
        nb::arg("field"), nb::arg("capsules"), nb::arg("transforms"), nb::arg("margin") = 1.0, nb::arg("threads") = 1,
        nb::arg("with_clearance") = false,
        "1 where every capsule (k, 8: link, a, b, r in its link frame) is proven clear of the field by r + margin "
        "at the pose; transforms (n, links, 3, 4) map each link frame to the field frame. with_clearance: also the "
        "certified clearance per pose (min over capsules of distance - r; -inf where not proven).");
    m.def(
        "field_check_swept",
        [to_caps, check_shape](const PartField& f, InD caps, InD XA, InD XB, double margin, int threads) {
            check_shape(XA, "field_check_swept");
            check_shape(XB, "field_check_swept");
            if (XA.shape(0) != XB.shape(0) || XA.shape(1) != XB.shape(1))
                throw std::invalid_argument("field_check_swept: XA and XB differ in shape");
            std::vector<Capsule> C = to_caps(caps);
            const std::size_t n = XA.shape(0), L = XA.shape(1);
            std::unique_ptr<std::uint8_t[]> out(new std::uint8_t[n > 0 ? n : 1]);
            {
                nb::gil_scoped_release unlocked;
                field_check_swept(f, C.data(), C.size(), XA.data(), XB.data(), n, L, margin, out.get(), threads);
            }
            std::uint8_t* p = out.release();
            nb::capsule owner(p, [](void* q) noexcept { delete[] static_cast<std::uint8_t*>(q); });
            const std::size_t shape[1] = {n};
            return nb::ndarray<nb::numpy, std::uint8_t, nb::ndim<1>>(p, 1, shape, owner);
        },
        nb::arg("field"), nb::arg("capsules"), nb::arg("transforms_a"), nb::arg("transforms_b"),
        nb::arg("margin") = 1.0, nb::arg("threads") = 1,
        "1 where the convex hull of every capsule at the two poses (Tesseract's cast model) is proven clear.");
    m.def(
        "field_counters",
        []() {
            FieldCounters c = field_counters();
            nb::dict r;
            r["poses"] = c.poses;
            r["proven"] = c.proven;
            r["capsules"] = c.capsules;
            r["lookups"] = c.lookups;
            return r;
        },
        "Field prefilter work counters since the last reset: poses, proven, capsules, lookups.");
    m.def("reset_field_counters", &reset_field_counters);

    // ---- Z-map cuts from arrays (no CLPoint objects): one (n, 3) or (n, 4) float64 array per pass
    m.def(
        "cut_passes_arrays",
        [](ZMap& stock, const Cutter& cutter, nb::list passes, int threads) {
            std::vector<std::vector<CLPoint>> P;
            P.reserve(passes.size());
            for (nb::handle h : passes) {
                auto a = nb::cast<InD>(h);
                if (a.ndim() != 2 || (a.shape(1) != 3 && a.shape(1) != 4))
                    throw std::invalid_argument("cut_passes_arrays: each pass (n, 3) or (n, 4) float64, C order");
                const std::size_t n = a.shape(0), w = a.shape(1);
                std::vector<CLPoint> ps(n);
                const double* d = a.data();
                for (std::size_t k = 0; k < n; ++k) {
                    ps[k].x = d[w * k];
                    ps[k].y = d[w * k + 1];
                    ps[k].z = d[w * k + 2];
                    ps[k].contact = w == 3 ? true : d[w * k + 3] != 0.0;
                }
                P.push_back(std::move(ps));
            }
            nb::gil_scoped_release unlocked;
            if (cutter.kind == CutterKind::Disc || threads == 1)
                cut_passes(stock, cutter, P);
            else
                cut_passes_threaded(stock, cutter, P, threads);
        },
        nb::arg("stock"), nb::arg("cutter"), nb::arg("passes"), nb::arg("threads") = 0,
        "cut_passes with each pass given as an (n, 3) array (x, y, z; contact true) or (n, 4) array (x, y, z, contact "
        "!= 0), float64, C order. Row-band threads as cut_passes_threaded (a disc cutter or threads == 1: the serial "
        "kernel). The stock is bit for bit the one cut_passes gives on the same CL points.");

    // ---- closed-form kinematics over arrays (include/lithocam/kinematics.hpp; analytic_ik.py is the reference)
    auto to_arm = [](InD a) {
        if (a.ndim() != 1 || a.shape(0) != 94) throw std::invalid_argument("arm: float64 vector of 94 (AnalyticIK._cxx)");
        const double* d = a.data();
        PoeArm arm;
        arm.kind = static_cast<int>(d[0]);
        std::size_t o = 1;
        for (int k = 0; k < 6; ++k)
            for (int i = 0; i < 3; ++i) arm.w[k][i] = d[o++];
        for (int k = 0; k < 6; ++k)
            for (int i = 0; i < 3; ++i) arm.p[k][i] = d[o++];
        for (int i = 0; i < 16; ++i) arm.M[i] = d[o++];
        for (int i = 0; i < 16; ++i) arm.Minv[i] = d[o++];
        double* v[7] = {arm.W, arm.W_tool, arm.a6, arm.P45, arm.P56, arm.P56_tool, arm.a4};
        for (double* x : v)
            for (int i = 0; i < 3; ++i) x[i] = d[o++];
        arm.verify_m = d[o++];
        arm.verify_rad = d[o++];
        arm.acos_tol = d[o++];
        arm.singular = d[o++];
        return arm;
    };
    m.def(
        "poe_fk",
        [to_arm](InD arm_v, InD Q, int threads) {
            const PoeArm arm = to_arm(arm_v);
            if (Q.ndim() != 2 || Q.shape(1) != 6) throw std::invalid_argument("poe_fk: Q (n, 6)");
            const std::size_t n = Q.shape(0);
            std::unique_ptr<double[]> T(new double[n > 0 ? 16 * n : 1]);
            {
                nb::gil_scoped_release unlocked;
                poe_fk(arm, Q.data(), n, T.get(), threads);
            }
            const std::size_t shape[3] = {n, 4, 4};
            return owned<3>(std::move(T), shape);
        },
        nb::arg("arm"), nb::arg("Q"), nb::arg("threads") = 1,
        "(n, 4, 4) tool0 poses of joint rows Q (n, 6) (AnalyticIK.fk in C++).");
    m.def(
        "poe_ik",
        [to_arm](InD arm_v, InD T, nb::object hint, int threads) {
            const PoeArm arm = to_arm(arm_v);
            if (T.ndim() != 3 || T.shape(1) != 4 || T.shape(2) != 4) throw std::invalid_argument("poe_ik: T (n, 4, 4)");
            const std::size_t n = T.shape(0);
            const double* h = nullptr;
            InD H;
            if (!hint.is_none()) {
                H = nb::cast<InD>(hint);
                if (H.ndim() != 2 || H.shape(0) != n || H.shape(1) != 6)
                    throw std::invalid_argument("poe_ik: hint (n, 6) or None");
                h = H.data();
            }
            std::unique_ptr<double[]> Q(new double[n > 0 ? 48 * n : 1]);
            std::unique_ptr<std::uint8_t[]> V(new std::uint8_t[n > 0 ? 8 * n : 1]);
            {
                nb::gil_scoped_release unlocked;
                poe_ik(arm, T.data(), n, h, Q.get(), V.get(), threads);
            }
            const std::size_t qs[3] = {n, 8, 6};
            const std::size_t vs[2] = {n, 8};
            std::uint8_t* p = V.release();
            nb::capsule owner(p, [](void* q) noexcept { delete[] static_cast<std::uint8_t*>(q); });
            return nb::make_tuple(owned<3>(std::move(Q), qs),
                                  nb::ndarray<nb::numpy, std::uint8_t, nb::ndim<2>>(p, 2, vs, owner));
        },
        nb::arg("arm"), nb::arg("T"), nb::arg("hint") = nb::none(), nb::arg("threads") = 1,
        "Every branch of the tool0 poses T (n, 4, 4): (Q (n, 8, 6) in [-pi, pi), valid (n, 8) uint8), as "
        "AnalyticIK.solve (branch codes, singular hints and the FK verification the same).");
    m.def(
        "ladder_edge_weights",
        [](InD Qa, InD Qb, nb::object Ea, nb::object Eb, double max_step, double ext_max_step, double ext_weight,
           int threads) {
            if (Qa.ndim() != 2 || Qb.ndim() != 2 || Qa.shape(1) != Qb.shape(1))
                throw std::invalid_argument("ladder_edge_weights: Qa (na, dof), Qb (nb, dof)");
            const std::size_t na = Qa.shape(0), nbn = Qb.shape(0), dof = Qa.shape(1);
            const double *ea = nullptr, *eb = nullptr;
            In1 EA, EB;
            if (!Ea.is_none() && !Eb.is_none()) {
                EA = nb::cast<In1>(Ea);
                EB = nb::cast<In1>(Eb);
                if (EA.shape(0) != na || EB.shape(0) != nbn)
                    throw std::invalid_argument("ladder_edge_weights: Ea (na,), Eb (nb,)");
                ea = EA.data();
                eb = EB.data();
            }
            std::unique_ptr<double[]> W(new double[na * nbn > 0 ? na * nbn : 1]);
            {
                nb::gil_scoped_release unlocked;
                ladder_edge_weights(Qa.data(), na, Qb.data(), nbn, dof, ea, eb, max_step, ext_max_step, ext_weight,
                                    W.get(), threads);
            }
            const std::size_t shape[2] = {na, nbn};
            return owned<2>(std::move(W), shape);
        },
        nb::arg("Qa"), nb::arg("Qb"), nb::arg("Ea") = nb::none(), nb::arg("Eb") = nb::none(),
        nb::arg("max_step") = 0.0, nb::arg("ext_max_step") = 0.0, nb::arg("ext_weight") = 1.0,
        nb::arg("threads") = 1,
        "planner._edge_w in C++: (na, nb) edge costs, +inf where a step is above its limit; bit for bit numpy.");
    m.def(
        "ladder_relax",
        [](In1 cost, InD Qa, InD Qb, nb::object Ea, nb::object Eb, nb::object nc, double max_step,
           double ext_max_step, double ext_weight, int threads) {
            if (Qa.ndim() != 2 || Qb.ndim() != 2 || Qa.shape(1) != Qb.shape(1) || cost.shape(0) != Qa.shape(0))
                throw std::invalid_argument("ladder_relax: cost (na,), Qa (na, dof), Qb (nb, dof)");
            const std::size_t na = Qa.shape(0), nbn = Qb.shape(0), dof = Qa.shape(1);
            const double *ea = nullptr, *eb = nullptr, *pc = nullptr;
            In1 EA, EB, NC;
            if (!Ea.is_none() && !Eb.is_none()) {
                EA = nb::cast<In1>(Ea);
                EB = nb::cast<In1>(Eb);
                if (EA.shape(0) != na || EB.shape(0) != nbn)
                    throw std::invalid_argument("ladder_relax: Ea (na,), Eb (nb,)");
                ea = EA.data();
                eb = EB.data();
            }
            if (!nc.is_none()) {
                NC = nb::cast<In1>(nc);
                if (NC.shape(0) != nbn) throw std::invalid_argument("ladder_relax: nc (nb,)");
                pc = NC.data();
            }
            if (na == 0) throw std::invalid_argument("ladder_relax: an empty layer has no argmin");
            std::unique_ptr<double[]> out(new double[nbn > 0 ? nbn : 1]);
            std::unique_ptr<std::int64_t[]> arg(new std::int64_t[nbn > 0 ? nbn : 1]);
            {
                nb::gil_scoped_release unlocked;
                ladder_relax(cost.data(), Qa.data(), na, Qb.data(), nbn, dof, ea, eb, pc, max_step, ext_max_step,
                             ext_weight, out.get(), arg.get(), threads);
            }
            const std::size_t shape[1] = {nbn};
            std::int64_t* p = arg.release();
            nb::capsule owner(p, [](void* q) noexcept { delete[] static_cast<std::int64_t*>(q); });
            return nb::make_tuple(owned<1>(std::move(out), shape),
                                  nb::ndarray<nb::numpy, std::int64_t, nb::ndim<1>>(p, 1, shape, owner));
        },
        nb::arg("cost"), nb::arg("Qa"), nb::arg("Qb"), nb::arg("Ea") = nb::none(), nb::arg("Eb") = nb::none(),
        nb::arg("nc") = nb::none(), nb::arg("max_step") = 0.0, nb::arg("ext_max_step") = 0.0,
        nb::arg("ext_weight") = 1.0, nb::arg("threads") = 1,
        "One forward step of planner._solve_layers without the weight matrix: (new cost (nb,), argmin row (nb,) "
        "int64) of (cost[:, None] + W) + nc[None, :] over the rows; bit for bit the numpy code.");

    m.def(
        "rate_sweeps",
        [](InD dq, In1 d, In1 amax, int max_sweeps) {
            if (dq.ndim() != 2 || dq.shape(0) != d.shape(0) || amax.shape(0) != dq.shape(1))
                throw std::invalid_argument("rate_sweeps: dq (m, dof), d (m,), amax (dof,)");
            const std::size_t m_ = dq.shape(0), dof = dq.shape(1);
            std::unique_ptr<double[]> out(new double[m_ > 0 ? m_ : 1]);
            for (std::size_t i = 0; i < m_; ++i) out[i] = d.data()[i];
            bool conv = true;
            int sweeps = 0;
            {
                nb::gil_scoped_release unlocked;
                sweeps = rate_sweeps(dq.data(), out.get(), m_, dof, amax.data(), max_sweeps, &conv);
            }
            const std::size_t shape[1] = {m_};
            return nb::make_tuple(owned<1>(std::move(out), shape), sweeps, conv);
        },
        nb::arg("dq"), nb::arg("d"), nb::arg("amax"), nb::arg("max_sweeps") = 2000,
        "The acceleration sweeps of ratecheck.slow_down (step 2): (new durations, sweeps, converged), bit for bit "
        "the Python loop.");

    using InI32_2 = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    m.def(
        "tree_fk",
        [](InI32_2 parent, InI32_2 type, InI32_2 qi, InD origin, InD axis, InD Q, InI32_2 out, nb::object frame,
           double scale, int threads) {
            const std::size_t L = parent.shape(0);
            if (type.shape(0) != L || qi.shape(0) != L || origin.ndim() != 3 || origin.shape(0) != L ||
                origin.shape(1) != 3 || origin.shape(2) != 4 || axis.ndim() != 2 || axis.shape(0) != L ||
                axis.shape(1) != 3)
                throw std::invalid_argument("tree_fk: parent, type, qi (L,), origin (L, 3, 4), axis (L, 3)");
            if (Q.ndim() != 2) throw std::invalid_argument("tree_fk: Q (n, dof)");
            const std::size_t n = Q.shape(0), dof = Q.shape(1), no = out.shape(0);
            std::vector<TreeLink> links(L);
            for (std::size_t i = 0; i < L; ++i) {
                links[i].parent = parent.data()[i];
                links[i].type = type.data()[i];
                links[i].qi = qi.data()[i];
                if (links[i].parent >= static_cast<int>(i)) throw std::invalid_argument("tree_fk: parent[i] >= i");
                if ((links[i].type == 1 || links[i].type == 2) &&
                    (links[i].qi < 0 || static_cast<std::size_t>(links[i].qi) >= dof))
                    throw std::invalid_argument("tree_fk: joint index outside Q");
                for (int k = 0; k < 12; ++k) links[i].origin[k] = origin.data()[12 * i + k];
                for (int k = 0; k < 3; ++k) links[i].axis[k] = axis.data()[3 * i + k];
            }
            for (std::size_t k = 0; k < no; ++k)
                if (out.data()[k] < 0 || static_cast<std::size_t>(out.data()[k]) >= L)
                    throw std::invalid_argument("tree_fk: out index outside the links");
            const double* f = nullptr;
            InD F;
            if (!frame.is_none()) {
                F = nb::cast<InD>(frame);
                if (F.ndim() != 2 || F.shape(0) < 3 || F.shape(1) != 4) throw std::invalid_argument("tree_fk: frame (3|4, 4)");
                f = F.data();
            }
            std::unique_ptr<double[]> X(new double[n * no > 0 ? 12 * n * no : 1]);
            {
                nb::gil_scoped_release unlocked;
                tree_fk(links.data(), L, Q.data(), n, dof, out.data(), no, f, scale, X.get(), threads);
            }
            const std::size_t shape[4] = {n, no, 3, 4};
            return owned<4>(std::move(X), shape);
        },
        nb::arg("parent"), nb::arg("type"), nb::arg("qi"), nb::arg("origin"), nb::arg("axis"), nb::arg("Q"),
        nb::arg("out"), nb::arg("frame") = nb::none(), nb::arg("scale") = 1.0, nb::arg("threads") = 1,
        "Link frames of a joint tree for every joint row Q (n, dof): (n, len(out), 3, 4), in `frame` (rigid 3x4 or "
        "4x4) with translations times `scale`; the layout field_check_poses takes.");

    // ZMap.tol (the generated class binds the other fields)
    nb::object property = nb::module_::import_("builtins").attr("property");
    nb::setattr(nb::type<ZMap>(), "tol",
                property(nb::cpp_function([](const ZMap& z) { return z.tol; }),
                         nb::cpp_function([](ZMap& z, double v) { z.tol = v; })));
}
