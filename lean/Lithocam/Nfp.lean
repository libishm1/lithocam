/-
Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
Source: frahan_proofs/FrahanProofs/Packing.lean. No-fit-polygon separation, the core of
python/src/lithocam/stoneplan/nest.py: a translation outside the NFP A - B leaves the parts disjoint.
-/
import Mathlib

namespace Lithocam

open Pointwise

variable {E : Type*} [AddCommGroup E]

/-- tex (NFP separation), overlap characterization: the part `B` translated by
`t` meets the fixed part `A` iff `t` lies in the no-fit polygon `A - B`. -/
theorem overlap_iff_mem_nfp (A B : Set E) (t : E) :
    (A ∩ (fun y => t + y) '' B).Nonempty ↔ t ∈ A - B := by
  constructor
  · rintro ⟨x, hxA, y, hy, rfl⟩
    -- x = t + y ∈ A ; witness (t + y) - y = t
    refine Set.mem_sub.2 ⟨t + y, hxA, y, hy, ?_⟩
    abel
  · rintro ⟨p, hp, q, hq, rfl⟩
    -- t = p - q ; the point p lies in A and in the translate of B (via q)
    refine ⟨p, hp, q, hq, ?_⟩
    show (p - q) + q = p
    abel

/-- tex (NFP separation), the packing guarantee: if the placement `t` avoids the
no-fit polygon `A - B`, the translated part is disjoint from `A` — no overlap.
This is the invariant the CNH nester's IFP/NFP construction enforces. -/
theorem nfp_separation (A B : Set E) (t : E) (ht : t ∉ A - B) :
    Disjoint A ((fun y => t + y) '' B) := by
  rw [Set.disjoint_iff_inter_eq_empty, ← Set.not_nonempty_iff_eq_empty]
  exact fun h => ht ((overlap_iff_mem_nfp A B t).1 h)

/-- Two placed parts `t₁ + P₁` and `t₂ + P₂` are disjoint when their relative
offset `t₂ - t₁` avoids the NFP `P₁ - P₂` — the pairwise nester invariant that,
applied over all pairs, gives the "zero overlap" contract. -/
theorem placed_disjoint_of_rel_not_mem_nfp (P₁ P₂ : Set E) (t₁ t₂ : E)
    (h : t₂ - t₁ ∉ P₁ - P₂) :
    Disjoint ((fun y => t₁ + y) '' P₁) ((fun y => t₂ + y) '' P₂) := by
  rw [Set.disjoint_iff_inter_eq_empty, ← Set.not_nonempty_iff_eq_empty]
  rintro ⟨x, ⟨a, ha, rfl⟩, b, hb, hxb⟩
  -- hxb : t₂ + b = t₁ + a ; then a - b = t₂ - t₁ ∈ P₁ - P₂, contradicting h
  refine h (Set.mem_sub.2 ⟨a, ha, b, hb, ?_⟩)
  have ht2 : t₂ = t₁ + a - b := by rw [eq_sub_iff_add_eq]; exact hxb
  rw [ht2]; abel

end Lithocam
