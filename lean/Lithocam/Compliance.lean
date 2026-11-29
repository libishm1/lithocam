/-
Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
Ported from the lit-pipeline review proofs (same author, stiffness_compliance.lean), relicensed under Apache-2.0 by
the author; generalised here from a square to a rectangular Jacobian (6 x n in lithocam).

Robot Cartesian compliance C = J K⁻¹ Jᵀ (interaction.cartesian_compliance, robot_linear_compliance, tcp_deflection,
materials.feed_limit). Mirrored by python/tests/test_lean_compliance.py. Only the algebra is checked; the joint
stiffness values are sourced proxies (lithocam.materials_mechanics).
-/
import Mathlib

namespace Lithocam

open Matrix

variable {m n : Type*} [Fintype m] [Fintype n] [DecidableEq n]

/-- Joint law τ = K dq, static balance τ = Jᵀ F and small motion ΔX = J dq give ΔX = (J K⁻¹ Jᵀ) F. -/
theorem deflection_is_compliance_times_wrench (J : Matrix m n ℝ) (K : Matrix n n ℝ) (hK : IsUnit K.det)
    (F : m → ℝ) (dq τ : n → ℝ) (ΔX : m → ℝ)
    (h_joint : τ = K *ᵥ dq) (h_static : τ = Jᵀ *ᵥ F) (h_motion : ΔX = J *ᵥ dq) :
    ΔX = (J * K⁻¹ * Jᵀ) *ᵥ F := by
  have hdq : dq = K⁻¹ *ᵥ τ := by
    rw [h_joint, mulVec_mulVec, nonsing_inv_mul _ hK, one_mulVec]
  rw [h_motion, hdq, h_static, mulVec_mulVec, mulVec_mulVec]

omit [Fintype m] in
/-- C is symmetric when the joint stiffness is. -/
theorem compliance_symmetric (J : Matrix m n ℝ) (K : Matrix n n ℝ) (hsym : Kᵀ = K) :
    (J * K⁻¹ * Jᵀ)ᵀ = J * K⁻¹ * Jᵀ := by
  rw [transpose_mul, transpose_mul, transpose_transpose, transpose_nonsing_inv, hsym, Matrix.mul_assoc]

/-- For a square, invertible J the compliance is the inverse of the Cartesian stiffness J⁻ᵀ K J⁻¹. -/
theorem compliance_inverse_of_stiffness (J K : Matrix n n ℝ) (hJ : IsUnit J.det) (hK : IsUnit K.det) :
    (J * K⁻¹ * Jᵀ) * ((Jᵀ)⁻¹ * K * J⁻¹) = 1 := by
  have hJt : IsUnit Jᵀ.det := by rwa [det_transpose]
  calc (J * K⁻¹ * Jᵀ) * ((Jᵀ)⁻¹ * K * J⁻¹)
      = J * K⁻¹ * (Jᵀ * (Jᵀ)⁻¹) * K * J⁻¹ := by simp only [Matrix.mul_assoc]
    _ = J * (K⁻¹ * K) * J⁻¹ := by
        rw [mul_nonsing_inv _ hJt]; simp only [Matrix.mul_one, Matrix.mul_assoc]
    _ = 1 := by rw [nonsing_inv_mul _ hK, Matrix.mul_one, mul_nonsing_inv _ hJ]

end Lithocam
