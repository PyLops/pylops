# Prox

Thresholding / proximal maps used by the sparsity solvers
(`pylops.optimization.cls_sparsity`).

| File | Status | Python | Obligation |
|------|--------|--------|------------|
| `SoftThreshold.lean` | done (real) | `_softthreshold` | prox of `τ‖·‖₁` |
| `SoftThresholdComplex.lean` | planned | `_softthreshold` (complex branch) | prox of `τ‖·‖₁` on `ℂⁿ` |
| `HardThreshold.lean` | planned | `_hardthreshold` | a minimizer of `½‖z - v‖² + τ‖z‖₀` (zeroes entries with magnitude ≤ √(2τ)) |
| `HalfThreshold.lean` | planned | `_halfthreshold` | a minimizer of the ℓ1/2 prox objective |

The percentile variants choose the threshold from the data at every iteration,
so they are not the prox of a fixed function and have no prox obligation.
