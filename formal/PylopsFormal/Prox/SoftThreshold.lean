/-
Copyright (c) 2026 PyLops developers. All rights reserved.
Released under the LGPL-3.0 license as described in the file LICENSE.
-/
module

public import Mathlib

/-!
# Optimality of soft thresholding

`pylops.optimization.cls_sparsity._softthreshold` implements, for real arrays,

    np.maximum(np.abs(x) - thresh, 0.0) * np.sign(x)

This file proves that it is the proximal operator of `τ ‖·‖₁`, i.e. that it
minimizes `½ ‖z - v‖² + τ ‖z‖₁`, which is the property ISTA and FISTA rely on
when applying the thresholding step with `τ = ε α / 2`.
-/

@[expose] public section

namespace PylopsFormal

/-- Scalar soft thresholding, as in `_softthreshold` (`Real.sign 0 = 0`,
matching `np.sign`). -/
noncomputable def softThresh (τ v : ℝ) : ℝ :=
  max (|v| - τ) 0 * Real.sign v

/-- Scalar objective minimized by soft thresholding. -/
noncomputable def proxObj (τ v z : ℝ) : ℝ :=
  (1 / 2) * (z - v) ^ 2 + τ * |z|

lemma softThresh_of_gt {τ v : ℝ} (h : τ < v) (hτ : 0 ≤ τ) : softThresh τ v = v - τ := by
  have hv : 0 < v := by linarith
  rw [softThresh, Real.sign_of_pos hv, abs_of_pos hv, max_eq_left (by linarith), mul_one]

lemma softThresh_of_lt_neg {τ v : ℝ} (h : v < -τ) (hτ : 0 ≤ τ) : softThresh τ v = v + τ := by
  have hv : v < 0 := by linarith
  rw [softThresh, Real.sign_of_neg hv, abs_of_neg hv, max_eq_left (by linarith)]
  ring

lemma softThresh_of_abs_le {τ v : ℝ} (h : |v| ≤ τ) : softThresh τ v = 0 := by
  rw [softThresh, max_eq_right (by linarith), zero_mul]

/-- **Prox optimality (scalar).** For `τ ≥ 0`, `softThresh τ v` minimizes
`½ (z - v)² + τ |z|`. -/
theorem softThresh_isMin {τ : ℝ} (hτ : 0 ≤ τ) (v z : ℝ) :
    proxObj τ v (softThresh τ v) ≤ proxObj τ v z := by
  unfold proxObj
  rcases lt_or_ge τ v with h | h
  · rw [softThresh_of_gt h hτ, abs_of_pos (by linarith)]
    rcases abs_cases z with ⟨hz, _⟩ | ⟨hz, _⟩ <;> rw [hz] <;> nlinarith [sq_nonneg (z - v + τ)]
  rcases lt_or_ge v (-τ) with h' | h'
  · rw [softThresh_of_lt_neg h' hτ, abs_of_neg (by linarith)]
    rcases abs_cases z with ⟨hz, _⟩ | ⟨hz, _⟩ <;> rw [hz] <;> nlinarith [sq_nonneg (z - v - τ)]
  · rw [softThresh_of_abs_le (abs_le.mpr ⟨h', h⟩), abs_zero]
    rcases abs_cases z with ⟨hz, _⟩ | ⟨hz, _⟩ <;> rw [hz] <;> nlinarith [sq_nonneg z]

/-- **Prox optimality (vector).** Element-wise soft thresholding of `v`
minimizes `½ ‖z - v‖₂² + τ ‖z‖₁` over `z : Fin n → ℝ`. -/
theorem softThresh_vec_isMin {n : ℕ} {τ : ℝ} (hτ : 0 ≤ τ) (v z : Fin n → ℝ) :
    ∑ i, proxObj τ (v i) (softThresh τ (v i)) ≤ ∑ i, proxObj τ (v i) (z i) :=
  Finset.sum_le_sum fun i _ => softThresh_isMin hτ (v i) (z i)

end PylopsFormal
