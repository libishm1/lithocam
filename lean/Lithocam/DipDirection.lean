/-
Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0

Dip direction convention (stoneplan/orientation.py, src/discontinuity.cpp; the 180 degree fix of Frahan v0.1.0-0.1.2).
Frame x east, y north, z up; dip d, dip direction a (azimuth clockwise from north).
The upward normal is n = (sin d sin a, sin d cos a, cos d). The down-dip vector v = (cos d sin a, cos d cos a, -sin d)
lies in the plane (n . v = 0), descends (v_z <= 0 for d in [0, pi/2]) and its plan direction is (sin a, cos a), the
azimuth a. So the dip direction is the azimuth of the UPWARD normal's horizontal part; the downward pole -n points to
a + 180 (its trend), which is what the pre-fix code returned.
-/
import Mathlib

namespace Lithocam

open Real

/-- The down-dip vector lies in the plane: it is orthogonal to the upward normal. -/
theorem downdip_orthogonal (d a : ℝ) :
    (sin d * sin a) * (cos d * sin a) + (sin d * cos a) * (cos d * cos a) + cos d * (-sin d) = 0 := by
  have e : (sin d * sin a) * (cos d * sin a) + (sin d * cos a) * (cos d * cos a) + cos d * (-sin d)
      = sin d * cos d * (sin a ^ 2 + cos a ^ 2) - cos d * sin d := by ring
  rw [e, sin_sq_add_cos_sq]; ring

/-- The down-dip vector descends for a dip in [0, pi/2]. -/
theorem downdip_descends {d : ℝ} (h0 : 0 ≤ d) (h1 : d ≤ π / 2) : -sin d ≤ 0 := by
  have : 0 ≤ sin d := sin_nonneg_of_nonneg_of_le_pi h0 (by linarith [pi_pos])
  linarith

/-- The plan part of the down-dip vector is cos d times the unit vector of azimuth a (east = sin a, north = cos a),
and the plan part of the upward normal is sin d times the same unit vector: both point to the dip direction a. -/
theorem plan_parts_share_azimuth (d a : ℝ) :
    (cos d * sin a, cos d * cos a) = (cos d • (sin a, cos a) : ℝ × ℝ) ∧
    (sin d * sin a, sin d * cos a) = (sin d • (sin a, cos a) : ℝ × ℝ) := by
  constructor <;> simp [Prod.smul_mk, smul_eq_mul]

/-- The downward pole's plan part points the opposite way (azimuth a + pi): the pole trend, 180 degrees off the
dip direction. -/
theorem pole_plan_opposite (d a : ℝ) :
    (-(sin d * sin a), -(sin d * cos a)) = (sin d • (sin (a + π), cos (a + π)) : ℝ × ℝ) := by
  simp [Prod.smul_mk, smul_eq_mul, sin_add_pi, cos_add_pi]

end Lithocam