// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
// Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
// Property tests of lithocam/discontinuity.hpp: absolute dip direction (the 180 deg fix), pole round trip, set
// recovery on a synthetic jointed cloud, the merge-separation invariant (Lean Lithocam.JointSets.mergeKeep_separated).
#include <cmath>
#include <set>
#include <string>
#include <vector>

#include "check.hpp"
#include "lithocam/discontinuity.hpp"

using lithocam::P3;

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kD2R = kPi / 180.0;

double az_err(double a, double b) { return std::fabs(std::fmod(a - b + 540.0, 360.0) - 180.0); }

// The upward normal of a plane with this dip and dip direction (independent of the library).
P3 up_normal(double dip, double dd) {
    return {std::sin(dip * kD2R) * std::sin(dd * kD2R), std::sin(dip * kD2R) * std::cos(dd * kD2R), std::cos(dip * kD2R)};
}

// Points on parallel planes of one orientation, spacing `gap`, inside a cube of side `size`, jittered by `noise`.
void add_planes(std::vector<P3>& out, lcheck::Gen& g, double dip, double dd, double size, double gap, double step,
                double noise) {
    const P3 n = up_normal(dip, dd);
    P3 a = std::fabs(n.z) < 0.9 ? P3{n.y, -n.x, 0.0} : P3{0.0, n.z, -n.y};
    const double la = std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z);
    a = {a.x / la, a.y / la, a.z / la};
    const P3 b{n.y * a.z - n.z * a.y, n.z * a.x - n.x * a.z, n.x * a.y - n.y * a.x};
    const double c = size / 2;
    for (double off = -size; off <= size; off += gap)
        for (double u = -size; u <= size; u += step)
            for (double v = -size; v <= size; v += step) {
                P3 p{c + off * n.x + u * a.x + v * b.x, c + off * n.y + u * a.y + v * b.y,
                     c + off * n.z + u * a.z + v * b.z};
                if (p.x < 0 || p.y < 0 || p.z < 0 || p.x > size || p.y > size || p.z > size) continue;
                p.x += g.uniform(-noise, noise);
                p.y += g.uniform(-noise, noise);
                p.z += g.uniform(-noise, noise);
                out.push_back(p);
            }
}

}  // namespace

int main() {
    long cases = 0;

    // 1. The pinned absolute case: a plane dipping 30 deg toward EAST (z = -tan30 x) has dip direction 090.
    {
        double dip, dd;
        lithocam::dip_dipdir({0.5, 0.0, std::sqrt(3.0) / 2}, dip, dd);   // upward normal
        lcheck::expect(std::fabs(dip - 30.0) < 1e-9 && std::fabs(dd - 90.0) < 1e-9, "east-dipping plane is 30/090",
                       std::to_string(dip) + "/" + std::to_string(dd));
        lithocam::dip_dipdir({-0.5, 0.0, -std::sqrt(3.0) / 2}, dip, dd); // the downward pole, same plane
        lcheck::expect(std::fabs(dd - 90.0) < 1e-9, "pole sign does not change the dip direction", std::to_string(dd));
        // negative control: the Frahan v0.1.0-0.1.2 formula atan2(px, py) of the pole gives 270 for this plane
        const double old = std::fmod(std::atan2(-0.5, 0.0) / kD2R + 360.0, 360.0);
        lcheck::expect(std::fabs(old - 270.0) < 1e-9, "the pre-fix formula is the pole trend (270)");
        ++cases;
    }
    // 2. Every compass direction and dip: the dip direction is the azimuth of the down-dip line.
    lcheck::Gen g(20261114);
    for (int t = 0; t < 20000; ++t, ++cases) {
        const double dip = g.uniform(1.0, 89.0), dd = g.uniform(0.0, 360.0);
        const P3 n = up_normal(dip, dd);
        const double s = g.uniform(0.0, 1.0) < 0.5 ? -1.0 : 1.0;           // either normal sign
        double gd, gdd;
        lithocam::dip_dipdir({s * n.x, s * n.y, s * n.z}, gd, gdd);
        lcheck::expect(std::fabs(gd - dip) < 1e-7 && az_err(gdd, dd) < 1e-7, "dip_dipdir recovers dip / dip direction",
                       std::to_string(dip) + "/" + std::to_string(dd) + " -> " + std::to_string(gd) + "/" +
                           std::to_string(gdd));
        // down-dip line: in the plane, z < 0, plan azimuth = dip direction
        const P3 d{std::cos(dip * kD2R) * std::sin(dd * kD2R), std::cos(dip * kD2R) * std::cos(dd * kD2R),
                   -std::sin(dip * kD2R)};
        lcheck::expect(std::fabs(d.x * n.x + d.y * n.y + d.z * n.z) < 1e-12, "the down-dip line lies in the plane");
        const P3 p = lithocam::pole_from_dip_dipdir(dip, dd);
        lcheck::expect(p.z <= 0 && std::fabs(std::fabs(p.x * n.x + p.y * n.y + p.z * n.z) - 1.0) < 1e-12,
                       "pole_from_dip_dipdir is the plane's downward normal");
        const P3 a = lithocam::lower_hemisphere(n), b = lithocam::lower_hemisphere({-n.x, -n.y, -n.z});
        lcheck::expect(std::fabs(a.x - b.x) + std::fabs(a.y - b.y) + std::fabs(a.z - b.z) < 1e-12,
                       "lower_hemisphere(n) == lower_hemisphere(-n)");
    }
    // 3. Synthetic jointed cloud: two sets 60/090 and 30/270 are recovered with the right absolute dip directions.
    {
        std::vector<P3> cloud;
        lcheck::Gen gc(7);
        add_planes(cloud, gc, 60.0, 90.0, 600.0, 150.0, 12.0, 0.3);
        add_planes(cloud, gc, 30.0, 270.0, 600.0, 200.0, 12.0, 0.3);
        const lithocam::JointResult r = lithocam::joint_sets(cloud);
        lcheck::expect(r.sets.size() >= 2, "two sets found", std::to_string(r.sets.size()));
        const double want[2][2] = {{60.0, 90.0}, {30.0, 270.0}};
        for (const auto& w : want) {
            bool hit = false;
            for (const auto& s : r.sets)
                if (std::fabs(s.dip - w[0]) < 2.0 && az_err(s.dipdir, w[1]) < 2.0) hit = true;
            lcheck::expect(hit, "set " + std::to_string(w[0]) + "/" + std::to_string(w[1]) + " recovered");
        }
        // invariants: kept set poles pairwise >= merge_deg, point shares in [0, 1] summing to <= 1, partition
        double share = 0;
        for (size_t i = 0; i < r.sets.size(); ++i) {
            share += r.sets[i].point_share;
            for (size_t j = i + 1; j < r.sets.size(); ++j) {
                const P3 a = r.sets[i].pole, b = r.sets[j].pole;
                const double ang = std::acos(std::min(1.0, std::fabs(a.x * b.x + a.y * b.y + a.z * b.z))) / kD2R;
                lcheck::expect(ang >= 8.0 - 1e-9, "sets pairwise >= merge_deg apart", std::to_string(ang));
            }
        }
        lcheck::expect(share <= 1.0 + 1e-9, "point shares sum to <= 1");
        std::set<int> seen;
        bool disjoint = true;
        for (const auto& f : r.facets)
            for (int p : f.points)
                if (!seen.insert(p).second) disjoint = false;
        lcheck::expect(disjoint, "facets are disjoint point sets");
        // spacing = extent / joints (Frahan formula). With one facet per joint the 8 x median-gap threshold merges
        // all joints, so the value is the extent (documented limitation): only its range is checked here.
        for (const auto& s : r.sets)
            lcheck::expect(s.spacing > 0.0 && s.spacing <= 600.0 * std::sqrt(3.0), "ISRM spacing within the cloud",
                           std::to_string(s.spacing));
        cases += 1;
    }
    return lcheck::finish("discontinuity", cases);
}
