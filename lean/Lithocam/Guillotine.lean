/-
Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
Ported from Frahan StonePack (same author), relicensed under Apache-2.0 by the author.
Source: frahan_proofs/FrahanProofs/Guillotine.lean. A staged bed / strip / cross-cut layout is a guillotine
tree (separable fraction 1, stoneplan/guillotine.py); the guillotine DP has optimal substructure.
-/
import Mathlib

namespace Lithocam

/-- tex Theorem `thm:guillotine`: a guillotine-partitionable (equivalently,
diamond-wire-separable) layout — either a single `block`, or one full-span `cut`
into two guillotine sub-layouts. Being of this form IS wire-separability (a wire
cut = a full-span guillotine cut); the staged bed→strip→cross scheme builds such
a tree by construction, giving separable fraction `φ = 1`. -/
inductive GuillotineTree (Block : Type*) where
  | block : Block → GuillotineTree Block
  | cut : GuillotineTree Block → GuillotineTree Block → GuillotineTree Block

/-- The staged three-stage guillotine (bed cuts → strips → cross cuts) is, by
construction, a `GuillotineTree` — a full-span cut into strips, each a full-span
cut into blocks. Witnesses `thm:guillotine`'s `φ = 1` (fully separable). -/
def stagedThreeStage {Block : Type*} (strips : List (List Block)) :
    Option (GuillotineTree Block) :=
  let mkStrip : List Block → Option (GuillotineTree Block) := fun bs =>
    bs.foldr (fun b acc => match acc with
      | none => some (.block b)
      | some t => some (.cut (.block b) t)) none
  (strips.filterMap mkStrip).foldr (fun s acc => match acc with
    | none => some s
    | some t => some (.cut s t)) none

/-- tex Theorem `thm:guillodp`, optimal substructure (the Bellman recursion
`V(R) = max(place, cut)`): the optimum objective over the union of the
"single-block placement" options and the "full-span cut" options equals the
maximum of the two families' optima. This is the recursion the memoized DP
evaluates over the O(n²) distinct sub-rectangles. -/
theorem guillotine_dp_recursion {ι β : Type*} [DecidableEq ι] [SemilatticeSup β]
    (place cut : Finset ι) (val : ι → β)
    (hp : place.Nonempty) (hc : cut.Nonempty) :
    (place ∪ cut).sup' (hp.mono Finset.subset_union_left) val
      = (place.sup' hp val) ⊔ (cut.sup' hc val) :=
  Finset.sup'_union hp hc val

end Lithocam
