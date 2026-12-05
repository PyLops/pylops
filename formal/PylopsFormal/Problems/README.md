# Problems

Objectives, optimality conditions and certificates, stated for an abstract
operator `A : E →L[ℝ] F`. Several solvers can share a problem.

| File | Status | Problem | Solvers |
|------|--------|---------|---------|
| `Lasso.lean` | done | `‖y - Ax‖² + ε‖x‖₁`: weak duality, duality-gap certificate | ISTA, FISTA, SPGL1 (penalized form) |
| `LeastSquares.lean` | planned | `‖y - Ax‖²` (+ Tikhonov): normal equations, residual certificate | CG, CGLS, LSQR, NormalEquationsInversion, RegularizedInversion, PreconditionedInversion |
| `MixedL2L1.lean` | planned | `‖y - Ax‖² + Σ‖Rᵢx‖² + Σεⱼ‖Rⱼx‖₁` | SplitBregman |
| `IRLS.lean` | planned | Majorization of ℓ1 / robust data misfits | IRLS |
| `SparseRecovery.lean` | planned | ℓ0 problem, recovery conditions | OMP |
