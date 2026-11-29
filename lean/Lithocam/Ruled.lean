/-
Copyright 2026 The lithocam authors. SPDX-License-Identifier: Apache-2.0
Ported from the lit-pipeline review proofs (same author, ruled_surfaces.lean), relicensed under Apache-2.0 by the
author. The equations are those of Zhang et al. 2024, J. Comput. Des. Eng. 11(6), doi 10.1093/jcde/qwae094 (K2057):
R(u, v) = C(u) + v a(u) and the compensated surface R* = C + Δ N + v a.

Why it matters for lithocam: a 2D wire-saw profile (wiresaw_cnc, layouts xy and xyc) cuts a cylinder, a ruled
surface whose ruling direction a is constant (a' = 0). On such a surface the normal is the same along each ruling,
so offsetting the 2D profile by Δ is the 3D compensated surface. Mirrored by python/tests/test_validation_papers.py
(test_r05_zhang2024_kerf_offset_is_the_compensation).
-/
import Mathlib

namespace Lithocam

open Matrix

/-- K2057 (2), cylinder case: with a' = 0 the mixed product (C', a, a') vanishes, so the surface is developable. -/
theorem k2057_cylinder_developable (dC a : Fin 3 → ℝ) : dC ⬝ᵥ crossProduct a (0 : Fin 3 → ℝ) = 0 := by
  simp

/-- With a' = 0 the surface normal r_u × r_v = (C' + v a') × a is the same at every point of a ruling. -/
theorem k2057_normal_constant_on_ruling (dC a : Fin 3 → ℝ) (v w : ℝ) :
    crossProduct (dC + v • (0 : Fin 3 → ℝ)) a = crossProduct (dC + w • (0 : Fin 3 → ℝ)) a := by
  simp

/-- K2057 (3): the compensated surface is the original moved by Δ along N, at every (u, v). -/
theorem k2057_offset (C N a : Fin 3 → ℝ) (Δ v : ℝ) : (C + Δ • N + v • a) - (C + v • a) = Δ • N := by
  abel

end Lithocam
