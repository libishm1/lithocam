/-
Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
Ported from the author's earlier 3DCP kit (same author), relicensed under Apache-2.0 by the author.
(Source: the author's earlier earth-cob-3dp proof kit, Earth3dp/Dimensions.lean.)

A decidable dimension algebra (exponents of M, L, T) for the stress and rate quantities of
lithocam.printing.buildability. `decide` closes every goal, so a unit error in one of these criteria fails the build.
Mirrored by python/tests/test_lean_printing.py (test_dimensions_of_the_criteria).
-/
namespace Lithocam.Dim

structure Dim where
  M : Int
  L : Int
  T : Int
deriving DecidableEq, Repr

def mul (a b : Dim) : Dim := ⟨a.M + b.M, a.L + b.L, a.T + b.T⟩
def inv (a : Dim) : Dim := ⟨-a.M, -a.L, -a.T⟩
def div (a b : Dim) : Dim := mul a (inv b)
instance : Mul Dim := ⟨mul⟩
instance : Div Dim := ⟨div⟩

def one : Dim := ⟨0, 0, 0⟩
def mass : Dim := ⟨1, 0, 0⟩
def length : Dim := ⟨0, 1, 0⟩
def time : Dim := ⟨0, 0, 1⟩
def velocity : Dim := length / time
def accel : Dim := velocity / time
def density : Dim := mass / (length * length * length)
def force : Dim := mass * accel
def pressure : Dim := force / (length * length)
def shearRate : Dim := one / time
def viscosity : Dim := pressure * time

/-- `ρ g H` (the bottom-layer stress of `check`) is a stress. -/
theorem rho_g_H_is_stress : density * accel * length = pressure := by decide

/-- A structuration rate (Pa/s) times a time is a stress. -/
theorem Athix_t_is_stress : (pressure / time) * time = pressure := by decide

/-- `ρ g h / T` (`required_A_thix`) is a stress rate, comparable with `A_thix`. -/
theorem rho_g_h_per_T_is_stress_rate : density * accel * length / time = pressure / time := by decide

/-- A Bingham viscous stress `μ γ̇` (`q_bingham_pipe`) is a stress. -/
theorem bingham_term_is_stress : viscosity * shearRate = pressure := by decide

/-- Greenhill: `E I / q` with `q` a weight per length has the dimension length³. -/
theorem greenhill_dim :
    pressure * (length * length * length * length) / (force / length) = length * length * length := by decide

end Lithocam.Dim
