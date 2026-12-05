/-
Copyright (c) 2026 PyLops developers. All rights reserved.
Released under the LGPL-3.0 license as described in the file LICENSE.
-/
module

public import PylopsFormal.Foundations.Norms

/-!
# Duality-gap certificate for the L1-regularized least-squares problem

This file proves the statements behind
`pylops.optimization.certificates.lasso_dualitygap`, which is used by
`pylops.optimization.callback.DualityGapCallback` and by the `certtol` option of
`pylops.optimization.sparsity.ista` / `fista`.

Units follow the ISTA/FISTA docstrings:

  J(x) = ‖y - Op x‖₂² + ε ‖x‖₁,      D(u) = ‖y‖₂² - ‖y - u‖₂²,

with dual feasibility ‖Opᴴ u‖_∞ ≤ ε / 2.

The model space is `EuclideanSpace ℝ (Fin n)` (the ℓ1 norm needs coordinates);
the data space `F` is any real Hilbert space, so the results apply to every
backend that implements a bounded linear operator and its adjoint (NumPy, CuPy,
JAX, MPI, ...).

Correspondence with the Python code (`lasso_dualitygap`):

| Python                                     | Lean                          |
|--------------------------------------------|-------------------------------|
| `resnorm2 + eps * xnorm1`                  | `lassoObj A y ε x`            |
| `gradmax = max(abs(Op.rmatvec(res)))`      | `M` in `scaledResidual_feasible` |
| `scale = 1 if gradmax <= tau else tau / gradmax` | `residualScale ε M`     |
| `ynorm2 - ymunorm2`                        | `dualObj y (s • r)`           |
| `primal - dual`                            | the bound in `dualityGap_certificate` |

The results are stated over exact real numbers; rounding errors of the floating
point implementation are not covered.
-/

@[expose] public section

open scoped InnerProductSpace

namespace PylopsFormal

variable {n : ℕ} {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [CompleteSpace F]

/-- Primal objective of ISTA/FISTA: `J(x) = ‖y - Op x‖² + ε ‖x‖₁`. -/
def lassoObj (A : EuclideanSpace ℝ (Fin n) →L[ℝ] F) (y : F) (ε : ℝ)
    (x : EuclideanSpace ℝ (Fin n)) : ℝ :=
  ‖y - A x‖ ^ 2 + ε * l1 x

/-- Dual objective: `D(u) = ‖y‖² - ‖y - u‖²`. -/
def dualObj (y u : F) : ℝ :=
  ‖y‖ ^ 2 - ‖y - u‖ ^ 2

/-- Dual feasibility: `‖Opᴴ u‖_∞ ≤ ε / 2`. -/
def DualFeasible (A : EuclideanSpace ℝ (Fin n) →L[ℝ] F) (ε : ℝ) (u : F) : Prop :=
  ∀ i, |(ContinuousLinearMap.adjoint A u).ofLp i| ≤ ε / 2

/-- Scaling of the residual used by `lasso_dualitygap`, given an upper bound `M`
on `‖Opᴴ r‖_∞` (in the code, `M` is exactly `‖Opᴴ r‖_∞`). -/
noncomputable def residualScale (ε M : ℝ) : ℝ :=
  if M ≤ ε / 2 then 1 else (ε / 2) / M

/-- Gap identity: `J(x) - D(u) = ‖r - u‖² - 2 ⟪Opᴴ u, x⟫ + ε ‖x‖₁`, with
`r = y - Op x`. -/
lemma lassoObj_sub_dualObj (A : EuclideanSpace ℝ (Fin n) →L[ℝ] F) (y : F) (ε : ℝ)
    (x : EuclideanSpace ℝ (Fin n)) (u : F) :
    lassoObj A y ε x - dualObj y u =
      ‖(y - A x) - u‖ ^ 2 - 2 * ⟪ContinuousLinearMap.adjoint A u, x⟫_ℝ + ε * l1 x := by
  unfold lassoObj dualObj
  rw [ContinuousLinearMap.adjoint_inner_left, norm_sub_sq_real (y - A x) u,
    norm_sub_sq_real y u, inner_sub_left, real_inner_comm (A x) u]
  ring

/-- Weak duality, in the strengthened form `D(u) + ‖r - u‖² ≤ J(x)`. -/
theorem weak_duality (A : EuclideanSpace ℝ (Fin n) →L[ℝ] F) (y : F) {ε : ℝ} {u : F}
    (hu : DualFeasible A ε u) (x : EuclideanSpace ℝ (Fin n)) :
    dualObj y u + ‖(y - A x) - u‖ ^ 2 ≤ lassoObj A y ε x := by
  have hid := lassoObj_sub_dualObj A y ε x u
  have hhol := abs_inner_le_l1 (ContinuousLinearMap.adjoint A u) x hu
  have hle := le_abs_self ⟪ContinuousLinearMap.adjoint A u, x⟫_ℝ
  linarith

/-- The duality gap is non-negative: this is the property checked by
`test_lasso_dualitygap_weakduality`. -/
theorem dualityGap_nonneg (A : EuclideanSpace ℝ (Fin n) →L[ℝ] F) (y : F) {ε : ℝ} {u : F}
    (hu : DualFeasible A ε u) (x : EuclideanSpace ℝ (Fin n)) :
    0 ≤ lassoObj A y ε x - dualObj y u := by
  have := weak_duality A y hu x
  nlinarith [sq_nonneg ‖(y - A x) - u‖]

/-- **Certificate.** For any dual-feasible `u`, the duality gap at `x` bounds the
suboptimality of `x` with respect to every other model `xstar`. -/
theorem dualityGap_certificate (A : EuclideanSpace ℝ (Fin n) →L[ℝ] F) (y : F) {ε : ℝ}
    {u : F} (hu : DualFeasible A ε u) (x xstar : EuclideanSpace ℝ (Fin n)) :
    lassoObj A y ε x - lassoObj A y ε xstar ≤ lassoObj A y ε x - dualObj y u := by
  have := weak_duality A y hu xstar
  nlinarith [sq_nonneg ‖(y - A xstar) - u‖]

lemma residualScale_nonneg {ε M : ℝ} (hε : 0 ≤ ε) (hM : 0 ≤ M) : 0 ≤ residualScale ε M := by
  unfold residualScale
  split_ifs
  · exact zero_le_one
  · positivity

/-- The scaled residual `u = s r` built by `lasso_dualitygap` is dual feasible,
for any residual `r` (not only `r = y - Op x`). -/
theorem scaledResidual_feasible (A : EuclideanSpace ℝ (Fin n) →L[ℝ] F) {ε M : ℝ}
    (hε : 0 ≤ ε) (r : F) (hM : ∀ i, |(ContinuousLinearMap.adjoint A r).ofLp i| ≤ M) :
    DualFeasible A ε (residualScale ε M • r) := by
  intro i
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM i)
  rw [map_smul, PiLp.smul_apply, smul_eq_mul, abs_mul,
    abs_of_nonneg (residualScale_nonneg hε hM0)]
  unfold residualScale
  split_ifs with h
  · rw [one_mul]
    exact (hM i).trans h
  · have hMpos : 0 < M := by linarith
    calc ε / 2 / M * |(ContinuousLinearMap.adjoint A r).ofLp i|
        ≤ ε / 2 / M * M := mul_le_mul_of_nonneg_left (hM i) (by positivity)
      _ = ε / 2 := div_mul_cancel₀ _ hMpos.ne'

/-- End-to-end statement of what `lasso_dualitygap` certifies: with
`r = y - Op x`, `M = ‖Opᴴ r‖_∞` and `s = residualScale ε M`, the returned gap
`J(x) - D(s r)` bounds `J(x) - J(xstar)` for every `xstar`. -/
theorem lasso_dualitygap_sound (A : EuclideanSpace ℝ (Fin n) →L[ℝ] F) (y : F) {ε M : ℝ}
    (hε : 0 ≤ ε) (x : EuclideanSpace ℝ (Fin n))
    (hM : ∀ i, |(ContinuousLinearMap.adjoint A (y - A x)).ofLp i| ≤ M)
    (xstar : EuclideanSpace ℝ (Fin n)) :
    lassoObj A y ε x - lassoObj A y ε xstar ≤
      lassoObj A y ε x - dualObj y (residualScale ε M • (y - A x)) :=
  dualityGap_certificate A y (scaledResidual_feasible A hε (y - A x) hM) x xstar

/-- If `ε ≥ 2 ‖Opᴴ y‖_∞`, then `x = 0` is a minimizer: this is the analytic case
checked by `test_lasso_dualitygap_zerosolution`. -/
theorem zero_isMin (A : EuclideanSpace ℝ (Fin n) →L[ℝ] F) (y : F) {ε : ℝ}
    (hy : ∀ i, |(ContinuousLinearMap.adjoint A y).ofLp i| ≤ ε / 2)
    (xstar : EuclideanSpace ℝ (Fin n)) :
    lassoObj A y ε 0 ≤ lassoObj A y ε xstar := by
  have h := dualityGap_certificate A y hy 0 xstar
  have h0 : lassoObj A y ε 0 - dualObj y y = 0 := by
    simp [lassoObj, dualObj, l1]
  linarith

end PylopsFormal
