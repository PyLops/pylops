/-
Copyright (c) 2026 PyLops developers. All rights reserved.
Released under the LGPL-3.0 license as described in the file LICENSE.
-/
module

public import Mathlib

/-!
# Norms on the model space

Model vectors live in `EuclideanSpace ℝ (Fin n)`: the flattened PyLops model
vector of size `M = n`. These definitions are shared by every problem, prox and
solver file; they do not depend on any operator.
-/

@[expose] public section

open scoped InnerProductSpace

namespace PylopsFormal

variable {n : ℕ}

/-- ℓ1 norm of a model vector: `ncp.sum(ncp.abs(x))`. -/
def l1 (x : EuclideanSpace ℝ (Fin n)) : ℝ :=
  ∑ i, |x.ofLp i|

lemma l1_nonneg (x : EuclideanSpace ℝ (Fin n)) : 0 ≤ l1 x :=
  Finset.sum_nonneg fun _ _ => abs_nonneg _

/-- Hölder's inequality (ℓ∞ / ℓ1). -/
lemma abs_inner_le_l1 {c : ℝ} (v x : EuclideanSpace ℝ (Fin n)) (h : ∀ i, |v.ofLp i| ≤ c) :
    |⟪v, x⟫_ℝ| ≤ c * l1 x := by
  rw [PiLp.inner_apply]
  calc |∑ i, ⟪v.ofLp i, x.ofLp i⟫_ℝ|
      ≤ ∑ i, |⟪v.ofLp i, x.ofLp i⟫_ℝ| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ i, |v.ofLp i| * |x.ofLp i| := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [real_inner_eq_re_inner, RCLike.inner_apply, conj_trivial, RCLike.re_to_real,
          abs_mul, mul_comm]
    _ ≤ ∑ i, c * |x.ofLp i| :=
        Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (h i) (abs_nonneg _)
    _ = c * l1 x := (Finset.mul_sum _ _ _).symm

end PylopsFormal
