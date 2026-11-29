/-
Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
Ported from the author's earlier 3DCP kit (same author), relicensed under Apache-2.0 by the author.
(Sources: the author's earlier concrete-3dcp and earth-cob-3dp proof kits, Concrete3DCP.lean, V13.lean and
lean Earth3dp/Buildability.lean.)

The algebra behind lithocam.printing.buildability: build-up laws, the collapse utilisation, Greenhill buckling, the
layer-wise and continuous buildability bounds, maturity, the Bingham hose flow, the slump law and the bead area.
Mirrored by python/tests/test_lean_printing.py. Lean checks that the mathematics is internally consistent; it does not
show that mortar or earth obeys these models (python/tests/test_buildability_measured.py compares with prints).
-/
import Mathlib

namespace Lithocam.Printing

open Real

/-! ## Build-up laws (`BuildUp`) -/

/-- A linear law `P₀ + Ṗ t` with `Ṗ ≥ 0` never lets an older layer be weaker. -/
theorem linear_law_mono (P0 dP t1 t2 : ℝ) (hd : 0 ≤ dP) (ht : t1 ≤ t2) :
    P0 + dP * t1 ≤ P0 + dP * t2 := by nlinarith

/-- `E₀ r(t) + Ė g(t)` is non-decreasing for non-decreasing `r`, `g` and `E₀, Ė ≥ 0`. -/
theorem buildup_mono (E0 dE : ℝ) (r g : ℝ → ℝ) (hr : Monotone r) (hg : Monotone g) (hE0 : 0 ≤ E0)
    (hdE : 0 ≤ dE) : Monotone (fun t => E0 * r t + dE * g t) := by
  intro s t hst
  have h1 := mul_le_mul_of_nonneg_left (hr hst) hE0
  have h2 := mul_le_mul_of_nonneg_left (hg hst) hdE
  simp only
  linarith

/-- The Perrot shape `t_c (exp(t/t_c) − 1)` is never slower than the linear shape `t`. -/
theorem perrot_shape_ge_linear (tc t : ℝ) (htc : 0 < tc) : t ≤ tc * (Real.exp (t / tc) - 1) := by
  have h := Real.add_one_le_exp (t / tc)
  calc t = tc * (t / tc) := by field_simp
    _ ≤ tc * (Real.exp (t / tc) - 1) := by
        apply mul_le_mul_of_nonneg_left _ htc.le
        linarith

/-- The re-flocculation factor `r = r_D + (1 − r_D) min(t, t_rf)/t_rf` stays in `[r_D, 1]`. -/
theorem refloc_bounds (rD trf t : ℝ) (h1 : rD ≤ 1) (htrf : 0 < trf) (ht : 0 ≤ t) :
    rD ≤ rD + (1 - rD) * (min t trf / trf) ∧ rD + (1 - rD) * (min t trf / trf) ≤ 1 := by
  have hm0 : 0 ≤ min t trf / trf := div_nonneg (le_min ht htrf.le) htrf.le
  have hm1 : min t trf / trf ≤ 1 := (div_le_one htrf).2 (min_le_right t trf)
  have h1' : 0 ≤ 1 - rD := sub_nonneg.2 h1
  constructor
  · have := mul_nonneg h1' hm0; linarith
  · have := mul_le_of_le_one_right h1' hm1; linarith

/-- The re-flocculation factor is non-decreasing in age. -/
theorem refloc_mono (rD trf s t : ℝ) (h1 : rD ≤ 1) (htrf : 0 < trf) (hst : s ≤ t) :
    rD + (1 - rD) * (min s trf / trf) ≤ rD + (1 - rD) * (min t trf / trf) := by
  have hmin : min s trf ≤ min t trf := min_le_min_right trf hst
  have hdiv : min s trf / trf ≤ min t trf / trf := div_le_div_of_nonneg_right hmin htrf.le
  have := mul_le_mul_of_nonneg_left hdiv (sub_nonneg.2 h1)
  linarith

/-- The structuration shape `g = max(t − t_rf, 0)` is non-decreasing. -/
theorem refloc_g_mono (trf : ℝ) : Monotone (fun t : ℝ => max (t - trf) 0) := by
  intro s t hst
  exact max_le_max (by linarith) le_rfl

/-- With `r_D = τ_D/τ_S` and `t_rf = (τ_S − τ_D)/R_thix` (as `REFLOC_SETS` computes them), `τ_S r(t)` is Kruger's
linear re-flocculation `τ_D + R_thix t` for `t ≤ t_rf`. -/
theorem refloc_matches_kruger (τD τS R t : ℝ) (hS : τS ≠ 0) (hSD : τS - τD ≠ 0) (_hR : R ≠ 0) :
    τS * (τD / τS + (1 - τD / τS) * (t / ((τS - τD) / R))) = τD + R * t := by
  field_simp

/-- A pump that keeps only a fraction `f_irr ≤ 1` of the structure built during `t₀` ('reshear') never leaves more
cohesion than the shifted law ('shift'). -/
theorem reshear_le_shift (c0 dc t t0 firr : ℝ) (hdc : 0 ≤ dc) (ht0 : 0 ≤ t0) (hf : firr ≤ 1) :
    c0 + firr * dc * t0 + dc * t ≤ c0 + dc * (t + t0) := by
  nlinarith [mul_nonneg (sub_nonneg.2 hf) (mul_nonneg hdc ht0)]

/-! ## Maturity (`arrhenius_factor`) -/

/-- The Arrhenius equivalent-age factor is at least 1 when curing is warmer than the reference. -/
theorem arrhenius_factor_ge_one (Ea R T Tr : ℝ) (hEa : 0 ≤ Ea) (hR : 0 < R) (hTr : 0 < Tr) (hT : Tr ≤ T) :
    1 ≤ exp (Ea / R * (1 / Tr - 1 / T)) := by
  apply one_le_exp
  apply mul_nonneg (div_nonneg hEa hR.le)
  rw [sub_nonneg]
  exact one_div_le_one_div_of_le hTr hT

/-- With a non-decreasing law, a larger equivalent-age factor never lowers the property. -/
theorem maturity_mono (P : ℝ → ℝ) (hP : Monotone P) (f t : ℝ) (hf : 1 ≤ f) (ht : 0 ≤ t) : P t ≤ P (f * t) := by
  apply hP; nlinarith

/-! ## Collapse utilisation (`check`, `k_phi`) -/

/-- Mohr–Coulomb utilisation `U = (½(σ₁−σ₃) + ½(σ₁+σ₃) sin φ) / (c cos φ)`, tension positive. -/
noncomputable def util (s1 s3 c φ : ℝ) : ℝ :=
  ((s1 - s3) / 2 + (s1 + s3) / 2 * sin φ) / (c * cos φ)

/-- Cohesion from the unconfined strength and back: `c = f_c (1 − sin φ)/(2 cos φ)` (`k_phi`) inverts. -/
theorem cohesion_inverse (fc φ : ℝ) (hc : cos φ ≠ 0) (hs : 1 - sin φ ≠ 0) :
    2 * (fc * (1 - sin φ) / (2 * cos φ)) * cos φ / (1 - sin φ) = fc := by
  field_simp

/-- At φ = 0 (Tresca) the cohesion is half the unconfined strength: `k_phi 0 = 1/2`. -/
theorem tresca_cohesion (fc : ℝ) : fc * (1 - sin 0) / (2 * cos 0) = fc / 2 := by
  simp

/-- Uniaxial compression at exactly `f_c` gives utilisation 1 for every friction angle: lithocam's collapse
utilisation `ρ g H / f_c` is the Mohr–Coulomb utilisation of the bottom layer under uniaxial load. -/
theorem util_uniaxial_eq_one (fc φ : ℝ) (hfc : fc ≠ 0) (hc : cos φ ≠ 0) (hs : 1 - sin φ ≠ 0) :
    util 0 (-fc) (fc * (1 - sin φ) / (2 * cos φ)) φ = 1 := by
  unfold util
  have hden : fc * (1 - sin φ) / (2 * cos φ) * cos φ = fc * (1 - sin φ) / 2 := by
    rw [div_mul_eq_mul_div, mul_div_mul_right _ _ hc]
  have hnum : (0 - -fc) / 2 + (0 + -fc) / 2 * sin φ = fc * (1 - sin φ) / 2 := by ring
  rw [hden, hnum]
  exact div_self (div_ne_zero (mul_ne_zero hfc hs) two_ne_zero)

/-- The utilisation is homogeneous of degree 1 in the stresses, so `U` grows with the self-weight. -/
theorem util_homogeneous (s1 s3 c φ k : ℝ) : util (k * s1) (k * s3) c φ = k * util s1 s3 c φ := by
  unfold util
  ring

/-- A stronger layer (larger cohesion) never has a higher utilisation under the same stresses. -/
theorem util_antitone_c (s1 s3 c1 c2 φ : ℝ) (hcos : 0 < cos φ) (h1 : 0 < c1) (h12 : c1 ≤ c2)
    (hnum : 0 ≤ (s1 - s3) / 2 + (s1 + s3) / 2 * sin φ) : util s1 s3 c2 φ ≤ util s1 s3 c1 φ := by
  unfold util
  apply div_le_div_of_nonneg_left hnum (mul_pos h1 hcos)
  exact mul_le_mul_of_nonneg_right h12 hcos.le

/-! ## Greenhill buckling (`check`, `U_greenhill`) -/

/-- With `λ = 7.837 E I /(q L³)`, buckling (`λ < 1`) happens exactly when `L³ > 7.837 E I / q`. -/
theorem greenhill_criterion (E I q L : ℝ) (hq : 0 < q) (hL : 0 < L) :
    7.837 * E * I / (q * L ^ 3) < 1 ↔ 7.837 * E * I / q < L ^ 3 := by
  have hL3 : 0 < L ^ 3 := pow_pos hL 3
  rw [div_lt_one (mul_pos hq hL3), div_lt_iff₀ hq]
  constructor <;> intro h <;> nlinarith

/-- A stiffer section never has a lower critical height `(k E I / q)^{1/3}`. -/
theorem buckling_height_monotone (k I q E₁ E₂ : ℝ) (hk : 0 ≤ k) (hI : 0 ≤ I) (hq : 0 < q) (hE₁ : 0 ≤ E₁)
    (hE : E₁ ≤ E₂) : (k * E₁ * I / q) ^ ((1 : ℝ) / 3) ≤ (k * E₂ * I / q) ^ ((1 : ℝ) / 3) := by
  apply Real.rpow_le_rpow
  · positivity
  · apply div_le_div_of_nonneg_right _ hq.le
    have := mul_le_mul_of_nonneg_left hE hk
    exact mul_le_mul_of_nonneg_right this hI
  · norm_num

/-! ## Layer-wise and continuous buildability (`required_A_thix`, earth path of `check`) -/

/-- A single fresh layer stands if `ρ g h ≤ α τ₀`, i.e. `h ≤ α τ₀ /(ρ g)`. -/
theorem single_layer (ρ g h τ0 α : ℝ) (hρg : 0 < ρ * g) :
    ρ * g * h ≤ α * τ0 ↔ h ≤ α * τ0 / (ρ * g) := by
  rw [le_div_iff₀ hρg]; constructor <;> intro h <;> linarith

/-- First layer self-supporting and each layer interval adding one layer's worth of strength: no layer fails. -/
theorem layerwise_safe (ρ g h T τ0 A α : ℝ) (hfirst : ρ * g * h ≤ α * τ0) (hstep : ρ * g * h ≤ α * A * T) :
    ∀ n : ℕ, ρ * g * h * ((n : ℝ) + 1) ≤ α * (τ0 + A * ((n : ℝ) * T)) := by
  intro n
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have := mul_le_mul_of_nonneg_left hstep hn
  nlinarith

/-- Continuous version: structuration at least as fast as the load (`α A ≥ ρ g R`) never fails. -/
theorem linear_buildability_safe (ρ g R τ₀ A α : ℝ) (hα : 0 < α) (hτ : 0 ≤ τ₀) (hrate : ρ * g * R ≤ α * A) :
    ∀ t : ℝ, 0 ≤ t → ρ * g * R * t ≤ α * (τ₀ + A * t) := by
  intro t ht
  have h1 : ρ * g * R * t ≤ α * A * t := mul_le_mul_of_nonneg_right hrate ht
  have h2 : 0 ≤ α * τ₀ := mul_nonneg hα.le hτ
  nlinarith

/-- Slower structuration fails beyond `t* = α τ₀ / (ρ g R − α A)`; with `A = 0` (the earth path) the critical
height is `R t* = α τ₀ /(ρ g)`. -/
theorem linear_buildability_failure (ρ g R τ₀ A α : ℝ) (hslow : α * A < ρ * g * R) :
    ∀ t : ℝ, α * τ₀ / (ρ * g * R - α * A) < t → α * (τ₀ + A * t) < ρ * g * R * t := by
  intro t ht
  have hd : 0 < ρ * g * R - α * A := by linarith
  rw [div_lt_iff₀ hd] at ht
  nlinarith

/-- Calibration logic of the measured-print tests: if the failure layer `f k` is monotone in a strength multiplier,
a print that stood to `n_obs` layers while the model with `k_lo` fails earlier bounds the true multiplier from below
only. -/
theorem censored_lower_bound (f : ℝ → ℝ) (hf : Monotone f) (k_lo k_true n_obs : ℝ)
    (hlo : f k_lo < n_obs) (hobs : n_obs ≤ f k_true) : k_lo < k_true := by
  by_contra hcon
  have := hf (le_of_not_gt hcon)
  linarith

/-! ## Pumping and slump (`q_bingham_pipe`, `tau0_from_spread`) -/

/-- The Buckingham–Reiner factor `1 − (4/3)x + (1/3)x⁴` lies in `[0, 1]` for `x ∈ [0, 1]`. -/
theorem buckingham_reiner_factor (x : ℝ) (h0 : 0 ≤ x) (h1 : x ≤ 1) :
    0 ≤ 1 - 4 / 3 * x + 1 / 3 * x ^ 4 ∧ 1 - 4 / 3 * x + 1 / 3 * x ^ 4 ≤ 1 := by
  constructor
  · have : 1 - 4 / 3 * x + 1 / 3 * x ^ 4 = (1 - x) ^ 2 * (x ^ 2 + 2 * x + 3) / 3 := by ring
    rw [this]; positivity
  · have : x ^ 4 ≤ x := by
      have hx3 : x ^ 3 ≤ 1 := pow_le_one₀ h0 h1
      nlinarith [pow_nonneg h0 3]
    nlinarith

/-- The Roussel–Coussot spread law `τ₀ = 225 ρ g V² /(128 π² R⁵)` decreases with the spread radius. -/
theorem spread_law_antitone (ρ g V R1 R2 : ℝ) (hc : 0 ≤ 225 * ρ * g * V ^ 2) (hR1 : 0 < R1) (h : R1 ≤ R2) :
    225 * ρ * g * V ^ 2 / (128 * π ^ 2 * R2 ^ 5) ≤ 225 * ρ * g * V ^ 2 / (128 * π ^ 2 * R1 ^ 5) := by
  apply div_le_div_of_nonneg_left hc
  · positivity
  · have : R1 ^ 5 ≤ R2 ^ 5 := pow_le_pow_left₀ hR1.le h 5
    have hp : 0 < 128 * π ^ 2 := by positivity
    nlinarith

/-! ## Bead (`extrusion.flow`) -/

/-- Steady deposition at speed `V` of the flow `V h w` leaves a bead section of area `h w`. -/
theorem deposited_area (V h w : ℝ) (hV : V ≠ 0) : V * h * w / V = h * w := by
  field_simp

end Lithocam.Printing
