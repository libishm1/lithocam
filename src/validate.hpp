// Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
//
// Internal: argument checks at the public C++ boundary. Each check throws std::invalid_argument with a message that
// names the function, the argument and the value, for example "make_stock: cell = nan; must be finite and > 0".
// Bad numbers then stop at the boundary instead of reaching a float-to-int conversion, a division or an allocation
// size (undefined behaviour or a wrong grid).
#pragma once

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "lithocam/dropcutter.hpp"

namespace lithocam::detail {

[[noreturn]] inline void bad_arg(const char* fn, const char* arg, double v, const char* rule) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.17g", v);
    throw std::invalid_argument(std::string(fn) + ": " + arg + " = " + buf + "; " + rule);
}

inline void require_finite(const char* fn, const char* arg, double v) {
    if (!std::isfinite(v)) bad_arg(fn, arg, v, "must be finite");
}

inline void require_positive(const char* fn, const char* arg, double v) {
    if (!std::isfinite(v) || !(v > 0)) bad_arg(fn, arg, v, "must be finite and > 0");
}

// hi >= lo, both finite, and hi - lo finite.
inline void require_range(const char* fn, const char* lo_name, double lo, const char* hi_name, double hi) {
    require_finite(fn, lo_name, lo);
    require_finite(fn, hi_name, hi);
    if (!(hi >= lo)) bad_arg(fn, hi_name, hi, (std::string("must be >= ") + lo_name).c_str());
    if (!std::isfinite(hi - lo)) bad_arg(fn, hi_name, hi, (std::string("minus ") + lo_name + " overflows").c_str());
}

// The cutter's numbers: radius finite and > 0; Bull corner in [0, radius]; Cone half angle in (0, pi/2); Profile
// with segments; Disc thickness finite and > 0 and heading finite.
inline void require_cutter(const char* fn, const Cutter& c) {
    require_positive(fn, "cutter.radius", c.radius);
    switch (c.kind) {
        case CutterKind::Bull:
            if (!std::isfinite(c.corner) || !(c.corner >= 0) || !(c.corner <= c.radius))
                bad_arg(fn, "cutter.corner", c.corner, "must be in [0, radius]");
            break;
        case CutterKind::Cone:
            if (!std::isfinite(c.half_angle) || !(c.half_angle > 0) || !(c.half_angle < 1.5707963267948966))
                bad_arg(fn, "cutter.half_angle", c.half_angle, "must be in (0, pi/2)");
            break;
        case CutterKind::Profile:
            if (c.segs.empty()) throw std::invalid_argument(std::string(fn) + ": profile cutter has no segments");
            break;
        case CutterKind::Disc:
            require_positive(fn, "cutter.thickness", c.thickness);
            require_finite(fn, "cutter.heading", c.heading);
            break;
        default:
            break;
    }
}

// floor(v) as an int index clamped to [lo, hi]; NaN gives lo. No float-to-int conversion out of range.
inline int clamp_index(double v, int lo, int hi) {
    if (!(v >= lo)) return lo;
    if (!(v <= hi)) return hi;
    return static_cast<int>(v);
}

}  // namespace lithocam::detail
