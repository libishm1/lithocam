/-
Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
Source: frahan_proofs/FrahanProofs/Common.lean (clip, clipChain, convex skull). Mirrored by
python/tests/test_stoneplan_blockcut.py (ConvexPolyhedron.clip: subset, measure, idempotence, conservation).
-/
import Mathlib

open scoped RealInnerProductSpace

namespace Lithocam

open MeasureTheory
open scoped ENNReal

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- A closed half-space `{x | ⟪ν, x − p⟫ ≥ 0}` (tex: Definition
"Half-plane clip", §6). `normal` is ν, `base` is the point p on the
boundary line. -/
structure Halfplane (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E] where
  normal : E
  base : E

/-- The point set of the half-space. -/
def Halfplane.carrier (H : Halfplane E) : Set E :=
  {x | 0 ≤ ⟪H.normal, x - H.base⟫}

@[simp] theorem Halfplane.mem_carrier {H : Halfplane E} {x : E} :
    x ∈ H.carrier ↔ 0 ≤ ⟪H.normal, x - H.base⟫ := Iff.rfl

/-- A half-space is convex. (Support for tex Lemma `lem:sh` and
Theorem `thm:trim`: intersections of half-spaces are convex.) -/
theorem Halfplane.convex (H : Halfplane E) : Convex ℝ H.carrier := by
  intro x hx y hy a b ha hb hab
  simp only [Halfplane.mem_carrier] at hx hy ⊢
  have hb1 : H.base = (a + b) • H.base := by rw [hab, one_smul]
  have hxy : a • x + b • y - H.base = a • (x - H.base) + b • (y - H.base) := by
    calc a • x + b • y - H.base
        = a • x + b • y - (a + b) • H.base := by rw [← hb1]
      _ = a • (x - H.base) + b • (y - H.base) := by
          rw [add_smul, smul_sub, smul_sub]; abel
  rw [hxy, inner_add_right, real_inner_smul_right, real_inner_smul_right]
  have h1 : 0 ≤ a * ⟪H.normal, x - H.base⟫ := mul_nonneg ha hx
  have h2 : 0 ≤ b * ⟪H.normal, y - H.base⟫ := mul_nonneg hb hy
  linarith

/-- One wire cut: clip a region by a half-space. At the region level this
IS the set intersection (tex Lemma `lem:sh`: "Sutherland–Hodgman against a
single half-plane returns exactly the intersection"). -/
def clip (P : Set E) (H : Halfplane E) : Set E := P ∩ H.carrier

/-- tex Lemma `lem:sh`, subset half: a clip only removes material. -/
theorem clip_subset (P : Set E) (H : Halfplane E) : clip P H ⊆ P :=
  Set.inter_subset_left

/-- tex Lemma `lem:sh`, area half — for ANY measure (no measurability
needed: `measure_mono` holds via the outer measure): the clipped region
never gains area/volume. -/
theorem clip_measure_le [MeasurableSpace E] (μ : Measure E)
    (P : Set E) (H : Halfplane E) : μ (clip P H) ≤ μ P :=
  measure_mono (clip_subset P H)

/-- tex Lemma `lem:sh`, idempotence: repeating an identical wire cut is a
no-op, `clip (clip P H) H = clip P H`. Trivial at the region level
(`H.carrier ∩ H.carrier = H.carrier`). Stated because it is the exact
guarantee the `ConvexPolyhedron.ClipByHalfSpace` implementation must meet
and empirically FAILS on: re-clipping by a plane coincident with an
existing cap face inflates the computed volume (~2.8% of random cuts,
up to ~8× on thin slivers — see `outputs/2026-07-24/clip_verification`).
The spec is idempotent; the floating-point implementation is not. -/
@[simp] theorem clip_idempotent (P : Set E) (H : Halfplane E) :
    clip (clip P H) H = clip P H := by
  simp only [clip, Set.inter_assoc, Set.inter_self]

/-- The greedy-trim clip sequence (tex Definition "Greedy convex trim"):
apply the cuts in order. -/
def clipChain (P : Set E) : List (Halfplane E) → Set E
  | [] => P
  | H :: Hs => clipChain (clip P H) Hs

@[simp] theorem clipChain_nil (P : Set E) : clipChain P [] = P := rfl

/-- The chain output is exactly `P ∩ (every halfplane)` — the region
identity behind tex Theorem `thm:trim`'s
`P_out = ⋂ₜ Hₜ ∩ P`. -/
theorem clipChain_eq (P : Set E) (Hs : List (Halfplane E)) :
    clipChain P Hs = P ∩ {x | ∀ H ∈ Hs, x ∈ H.carrier} := by
  induction Hs generalizing P with
  | nil => simp
  | cons H Hs ih =>
      rw [clipChain, ih]
      ext x
      simp only [clip, Set.mem_inter_iff, Set.mem_setOf_eq, List.mem_cons,
        forall_eq_or_imp]
      tauto

/-- tex Theorem `thm:trim`, subset conclusion: the recovered blank is
contained in the input slab. -/
theorem clipChain_subset (P : Set E) (Hs : List (Halfplane E)) :
    clipChain P Hs ⊆ P := by
  rw [clipChain_eq]; exact Set.inter_subset_left

/-- tex Theorem `thm:trim`, area conclusion: the recovered-area ratio
(yield) is at most 1, for any measure. -/
theorem clipChain_measure_le [MeasurableSpace E] (μ : Measure E)
    (P : Set E) (Hs : List (Halfplane E)) :
    μ (clipChain P Hs) ≤ μ P :=
  measure_mono (clipChain_subset P Hs)

/-- The cut side of the chain is convex: an intersection of half-spaces. -/
theorem convex_chain_halfplanes (Hs : List (Halfplane E)) :
    Convex ℝ {x : E | ∀ H ∈ Hs, x ∈ H.carrier} := by
  have hEq : {x : E | ∀ H ∈ Hs, x ∈ H.carrier} = ⋂ H ∈ Hs, H.carrier := by
    ext x; simp
  rw [hEq]
  exact convex_iInter₂ fun H _ => H.convex

/-- tex Theorem `thm:trim`, convexity conclusion in the convex-input
case: clipping a convex slab by any sequence of wire cuts leaves a convex
blank inside the slab. (The non-convex-input case terminates at a convex
polygon via the reflex-count argument — staged in `Roadmap.lean`.) -/
theorem clipChain_convex {P : Set E} (hP : Convex ℝ P)
    (Hs : List (Halfplane E)) : Convex ℝ (clipChain P Hs) := by
  rw [clipChain_eq]
  exact hP.inter (convex_chain_halfplanes Hs)

section Potato

/-- The convex-skull value (tex Definition "Convex skull / potato"):
the best measure attainable by a convex subregion of `P`. (The tex
skull is the maximum-AREA convex polygon; at region level the value
is a supremum over all convex subsets.) -/
noncomputable def convexSkull [MeasurableSpace E] (μ : Measure E) (P : Set E) : ℝ≥0∞ :=
  ⨆ (C : Set E) (_ : Convex ℝ C ∧ C ⊆ P), μ C

/-- tex Theorem `thm:potato`, right inequality: the skull never beats
the slab, `area(convex skull) ≤ area(P)`. -/
theorem convexSkull_le [MeasurableSpace E] (μ : Measure E) (P : Set E) :
    convexSkull μ P ≤ μ P :=
  iSup₂_le fun _C hC => measure_mono hC.2

/-- Any feasible convex blank is dominated by the skull. -/
theorem le_convexSkull [MeasurableSpace E] (μ : Measure E) {P C : Set E}
    (hC : Convex ℝ C) (hCP : C ⊆ P) : μ C ≤ convexSkull μ P :=
  le_iSup₂ (f := fun (C : Set E) (_ : Convex ℝ C ∧ C ⊆ P) => μ C) C ⟨hC, hCP⟩

/-- tex Theorem `thm:potato`, left inequality: the greedy half-plane
trim returns SOME convex blank inside `P`, so its area is bounded by
the convex skull: `area(greedy Q) ≤ area(convex skull) ≤ area(P)`.

The hypothesis is convexity of the OUTPUT, which is exactly the
algorithm's guarantee (the greedy trim keeps cutting until the result is
convex — the reflex-elimination step, prose). Stated this way the bound
is non-vacuous precisely in the substantive regime: a NON-convex slab
`P`, whose skull is strictly smaller than `μ P`. (For convex `P` the
output convexity follows from `clipChain_convex`, but then the skull
degenerates to `μ P` and this adds nothing over `clipChain_measure_le` —
see `clipChain_le_convexSkull_of_convex`.) Chang–Yap exactness and
complexity are prose, not formalized. -/
theorem clipChain_le_convexSkull [MeasurableSpace E] (μ : Measure E)
    {P : Set E} (Hs : List (Halfplane E))
    (hout : Convex ℝ (clipChain P Hs)) :
    μ (clipChain P Hs) ≤ convexSkull μ P :=
  le_convexSkull μ hout (clipChain_subset P Hs)

/-- The convex-input corollary (vacuous as a potato bound — for convex `P`
the skull equals `μ P` — but recorded for completeness). -/
theorem clipChain_le_convexSkull_of_convex [MeasurableSpace E] (μ : Measure E)
    {P : Set E} (hP : Convex ℝ P) (Hs : List (Halfplane E)) :
    μ (clipChain P Hs) ≤ convexSkull μ P :=
  clipChain_le_convexSkull μ Hs (clipChain_convex hP Hs)

end Potato

end Lithocam
