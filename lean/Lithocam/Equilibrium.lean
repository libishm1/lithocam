/-
Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
Source: frahan_proofs/FrahanProofs/TierThree.lean (sections CRA, CRAduality). Stability as feasibility of a
convex set (stoneplan/equilibrium.py RBE): the admissible force set is convex, and an inadmissible load is
separated from it (the Farkas / Hahn-Banach alternative behind the 'infeasible = unstable' verdict).
-/
import Mathlib

namespace Lithocam

section CRA

variable {F L : Type*} [AddCommGroup F] [Module ℝ F] [AddCommGroup L] [Module ℝ L]

/-- tex Theorem `thm:cra` (static/safe theorem of limit analysis; Heyman;
Kao 2022 CRA). The static-admissibility predicate: the load `g` is carried by
some admissible self-stress `f` in the yield cone `K` with `A f = g`. The safe
theorem IDENTIFIES this with physical stability — that identification is the
cited modeling content of Heyman's lower-bound theorem, recorded here as a
definition rather than an unsound free-predicate axiom. -/
def StaticallyAdmissible (A : F →ₗ[ℝ] L) (K : Set F) (g : L) : Prop :=
  ∃ f ∈ K, A f = g

/-- tex Theorem `thm:cra`, the convex-program structure (PROVED): the set of
admissible self-stresses for a load `g` is convex whenever the yield set `K` is
convex (e.g. a second-order / Coulomb friction cone). This is the sense in
which "stability is feasibility of a convex (SOC) program": the feasible region
is `K ∩ A⁻¹{g}`, an intersection of the convex cone with an affine subspace. -/
theorem admissibleSet_convex (A : F →ₗ[ℝ] L) (K : Set F) (hK : Convex ℝ K)
    (g : L) : Convex ℝ (K ∩ A ⁻¹' {g}) :=
  hK.inter ((convex_singleton g).linear_preimage A)

end CRA

section CRAduality

variable {F L : Type*}
  [NormedAddCommGroup F] [NormedSpace ℝ F]
  [NormedAddCommGroup L] [NormedSpace ℝ L]

/-- tex Theorem `thm:cra`, the DUALITY CONVERSE (Gale/Farkas), PROVED: for a
convex yield set `K` and a load `g`, either the equilibrium `A f = g, f ∈ K` is
feasible (the assembly is safe), or a collapse mechanism `φ` strictly separates
`g` from every admissible internal force (`φ g < φ (A f)` for all `f ∈ K`, with
a strict gap) — i.e. a statically inadmissible load is certified by a mechanism.
This is the classical converse of the safe theorem; it reduces to Hahn–Banach
separation of the point `g` from the closed convex image `A '' K`. The closedness
of `A '' K` is the honest hypothesis the classical theorem needs (a
closedness / Slater condition), stated explicitly rather than hidden. -/
theorem cra_farkas (A : F →L[ℝ] L) (K : Set F) (hK : Convex ℝ K)
    (hclosed : IsClosed (A '' K)) (g : L) :
    (∃ f ∈ K, A f = g) ∨
    (∃ φ : StrongDual ℝ L, ∃ u : ℝ, φ g < u ∧ ∀ f ∈ K, u < φ (A f)) := by
  by_cases hg : g ∈ A '' K
  · obtain ⟨f, hf, hAf⟩ := hg
    exact Or.inl ⟨f, hf, hAf⟩
  · refine Or.inr ?_
    have hconv : Convex ℝ (A '' K) := hK.linear_image A.toLinearMap
    obtain ⟨φ, u, hgu, hbu⟩ := geometric_hahn_banach_point_closed hconv hclosed hg
    exact ⟨φ, u, hgu, fun f hf => hbu (A f) ⟨f, hf, rfl⟩⟩

end CRAduality

end Lithocam
