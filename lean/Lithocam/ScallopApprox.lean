/-
Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
Ported from the lit-pipeline review proofs (same author, scallop_stepover.lean, equation (2) of L3273_sub1),
relicensed under Apache-2.0 by the author, and tied to `Lithocam.maxStepover`.

The common shortcut O ≈ 2 √(2 R h) for the ball-end stepover overstates the exact bound 2 √(h (2R − h)) used by
lithocam (C++ max_stepover, studio local_stepover at zero curvature). A stepover at the shortcut leaves a scallop above
h. The tilt factor cos α of the source scales both sides. Mirrored by python/tests/test_lean_scallop_approx.py.
-/
import Mathlib
import Lithocam.Scallop

namespace Lithocam

open Real

/-- The exact radicand: R² − (R − h)² = h (2R − h). -/
theorem maxStepover_eq_radicand (R h : ℝ) : maxStepover R h = 2 * sqrt (R ^ 2 - (R - h) ^ 2) := by
  unfold maxStepover
  congr 2
  ring

/-- The shortcut never understates the stepover: it is an upper bound (for any tilt with cos α ≥ 0). -/
theorem stepover_approx_is_upper (R h α : ℝ) (hα : 0 ≤ cos α) :
    cos α * 2 * sqrt (R ^ 2 - (R - h) ^ 2) ≤ cos α * 2 * sqrt (2 * R * h) := by
  apply mul_le_mul_of_nonneg_left _ (mul_nonneg hα (by norm_num))
  apply sqrt_le_sqrt
  nlinarith [sq_nonneg h]

/-- The exact value is the shortcut times √(1 − h/(2R)). -/
theorem stepover_exact_over_approx (R h : ℝ) (hR : 0 < R) (hh : 0 ≤ h) :
    sqrt (R ^ 2 - (R - h) ^ 2) = sqrt (2 * R * h) * sqrt (1 - h / (2 * R)) := by
  rw [← sqrt_mul (by positivity)]
  congr 1
  field_simp
  ring

/-- In lithocam's terms: `maxStepover R h ≤ 2 √(2 R h)`. -/
theorem maxStepover_le_approx (R h : ℝ) : maxStepover R h ≤ 2 * sqrt (2 * R * h) := by
  have := stepover_approx_is_upper R h 0 (by rw [cos_zero]; norm_num)
  rw [maxStepover_eq_radicand]
  simpa [cos_zero] using this

end Lithocam
